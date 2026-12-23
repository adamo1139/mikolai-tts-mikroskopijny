"""Train MikołAI Mikroskopijny from Tyci annotations, on CPU or with torchrun."""

import argparse
import json
import math
import os
import time
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import soundfile as sf
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from .data import Batches, Corpus, collate
from .infer import speak
from .losses import Critics, SpectralLoss, acoustic_step, adversarial, discriminator
from .model import Config, TinyTTS, count_params
from .packed import Pack
from .text import frontend_fingerprint


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--acoustic-root", type=Path)
    p.add_argument("--pack", type=Path, help="Tyci v1 train pack, validated against --train")
    p.add_argument("--opus-batch-size", type=int, default=1024)
    p.add_argument("--gpu-crops", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fused-harmonics", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fused-adamw", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--profile-steps", type=int, default=0, help="Record an operator table after 10 steps")
    p.add_argument("--output", type=Path, required=True)
    start = p.add_mutually_exclusive_group()
    start.add_argument("--resume", type=Path)
    start.add_argument(
        "--init-hybrid", type=Path, help="Fine-tune PulseMel from a full 0.1 training checkpoint (EMA)"
    )
    p.add_argument(
        "--fir-taps", type=int, choices=(65, 129, 257, 513), help="PulseMel FIR length on initialization"
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--steps", type=int, default=150000)
    p.add_argument("--batch-size", "--max-batch", type=int, default=64, help="max utterances per process")
    p.add_argument(
        "--batch-frames",
        type=int,
        default=40000,
        help="padded frame budget per process, 0 for fixed batches",
    )
    p.add_argument(
        "--reset-sampler", action="store_true", help="restart sampling when changing batch limits on resume"
    )
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--crop", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    p.add_argument("--min-lr", type=float, help="cosine only, default 2e-5")
    p.add_argument("--warmup", type=int, help="cosine only, default 2000")
    p.add_argument("--gan-start", type=int, default=90000, help="first adversarial step, 0 to disable")
    p.add_argument("--critic-lr", type=float, default=2e-4)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--keep-every", type=int, default=10000)
    p.add_argument("--validation-batches", type=int, default=16)
    p.add_argument("--sample-every", type=int, default=10000)
    p.add_argument("--prompt", default="Wypad na plażę. Na plaży są same parawany, bez ludzi.")
    p.add_argument("--wandb", metavar="PROJECT", help="Log metrics and generated samples from rank 0")
    p.add_argument("--wandb-name", help="W&B run name (default: output directory name)")
    a = p.parse_args()
    if a.fir_taps is not None and not a.init_hybrid:
        p.error("--fir-taps requires --init-hybrid; resume reads the saved filter length")
    if a.reset_sampler and not a.resume:
        p.error("--reset-sampler requires --resume")
    if min(a.batch_frames, a.profile_steps) < 0:
        p.error("negative frame budget or profiling step count")
    if a.wandb_name and not a.wandb:
        p.error("--wandb-name requires --wandb PROJECT")
    if a.lr_schedule == "constant":
        if a.warmup or a.min_lr is not None:
            p.error("remove --warmup and --min-lr for constant LR or use --lr-schedule cosine")
        a.warmup = 0
        a.min_lr = a.learning_rate
    else:
        if a.warmup is None:
            a.warmup = 2000
        if a.min_lr is None:
            a.min_lr = 2e-5
    if (
        min(a.opus_batch_size, a.steps, a.batch_size, a.log_every, a.save_every, a.validation_batches) < 1
        or a.crop < 4
    ):
        p.error("positive intervals, steps, batch size and crop >= 4 required")
    if min(a.workers, a.seed, a.gan_start, a.warmup, a.keep_every, a.sample_every) < 0:
        p.error("negative counts are invalid")
    if not (0 < a.min_lr <= a.learning_rate and a.critic_lr > 0 and 0 <= a.ema < 1):
        p.error("invalid learning rates or EMA")
    return a


def lr_at(a, step):
    if a.lr_schedule == "constant":
        return a.learning_rate
    if step <= a.warmup:
        return a.learning_rate * step / a.warmup
    progress = (step - a.warmup) / max(1, a.steps - a.warmup)
    return a.min_lr + (a.learning_rate - a.min_lr) * (1 + math.cos(math.pi * progress)) / 2


def atomic_save(obj, path):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def barrier():
    if dist.is_initialized():
        dist.barrier()


def wrap(net):
    if not dist.is_initialized():
        return net
    return DistributedDataParallel(
        net,
        # acoustic_step places inputs explicitly. Moving every tensor here
        # would move GRU sequence lengths off the CPU on each CUDA rank.
        device_ids=None,
        broadcast_buffers=False,
        gradient_as_bucket_view=True,
    )


@torch.inference_mode()
def validate(net, valid, spectral, device, a):
    # Validation is sequential, so cap the batch for worst-case padding.
    size = (
        min(a.batch_size, max(1, a.batch_frames // int(max(valid.lengths))))
        if a.batch_frames
        else a.batch_size
    )
    loader = DataLoader(valid, batch_size=size, collate_fn=collate)
    total = 0
    sums = {}
    for i, b in enumerate(loader):
        if i >= a.validation_batches:
            break
        _, stats, _, _ = acoustic_step(net, net, b, spectral, device, a.crop, False)
        size = len(b["ids"])
        total += size
        for key, x in stats.items():
            sums[key] = sums.get(key, 0.0) + size * x
    result = {f"val_{k}": float(x) / total for k, x in sums.items()}
    if not all(map(math.isfinite, result.values())):
        raise RuntimeError("nonfinite validation")
    return result


def update(opt, module, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
    if not (torch.isfinite(norm) & torch.isfinite(loss.detach())).item():
        raise FloatingPointError("nonfinite gradients or loss")
    opt.step()
    return norm


def restore_optimizer(opt, saved):
    # AdamW selects the device for its step counters from the saved flags.
    for group in saved["param_groups"]:
        group.update(fused=opt.defaults["fused"], foreach=None)
    opt.load_state_dict(saved)


def sampler_offset(state, identity, reset):
    previous = {"batch_frames": 0, **state["identity"]}
    if reset:
        previous.update(batch_size=identity["batch_size"], batch_frames=identity["batch_frames"])
    if previous != identity:
        raise ValueError("incompatible resume data, world size, seed or batch limits (see --reset-sampler)")
    return state["step"] if reset else state.get("sampler_start", 0)


def start_wandb(a, settings, resources):
    import wandb

    # Only an in-place resume continues the previous history. Branches get a fresh ID.
    path = a.output / "wandb_run.json"
    previous = None
    if a.resume and a.resume.resolve() == (a.output / "last.pt").resolve() and path.exists():
        saved = json.loads(path.read_text())
        if saved["project"] == a.wandb:
            previous = saved["id"]
    tracker = resources.enter_context(
        wandb.init(
            project=a.wandb,
            name=a.wandb_name or a.output.name,
            dir=str(a.output.resolve()),
            id=previous,
            resume="allow" if previous else None,
            config=settings,
        )
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(id=tracker.id, project=a.wandb)))
    tmp.replace(path)
    tracker.define_metric("step")
    tracker.define_metric("*", step_metric="step")
    return tracker


def initialize_hybrid(net, state):
    """Reuse the EMA generator. A centered extension keeps the FIR delay unchanged."""
    if (
        state["format"] != 1
        or state["frontend"] != frontend_fingerprint()
        or state["config"] != Config().to_dict()
        or net.cfg.synth != "pulse"
    ):
        raise ValueError("expected a 0.1 generator for hybrid initialization")
    weights = dict(state["ema"])
    del weights["dsp.theta"]
    pad = (net.cfg.fir_taps - Config().fir_taps) // 2
    if pad < 0 or weights["dsp.fir"].shape != (Config().fir_taps,):
        raise ValueError("incompatible FIR length")
    weights["dsp.fir"] = torch.nn.functional.pad(weights["dsp.fir"], (pad, pad))
    if not all(torch.isfinite(v).all() for v in weights.values()):
        raise ValueError("nonfinite EMA weights")
    net.load_state_dict(weights, strict=True)


def run(a, rank, world, device, resources):
    out = a.output
    if rank == 0:
        out.mkdir(exist_ok=True, parents=True)
        if any(out.iterdir()) and not a.resume:
            raise FileExistsError("choose a new --output or use --resume")
        if a.resume and (out / "last.pt").exists() and a.resume.resolve() != (out / "last.pt").resolve():
            raise ValueError("resume last.pt in place or use a new --output")
    barrier()
    # Write small offsets once on rank 0. Workers read just the current JSONL records.
    if rank != 0:
        barrier()
    train = Corpus(a.train, a.acoustic_root, out)
    valid = Corpus(a.validation, a.acoustic_root, out)
    if rank == 0:
        barrier()
    if (
        train.speaker != valid.speaker
        or train.annotation != valid.annotation
        or train.digest == valid.digest
    ):
        raise ValueError("expected separate train and validation splits of one speaker and annotation run")
    amp = a.bf16 and device.type == "cuda"
    if amp and not torch.cuda.is_bf16_supported():
        raise ValueError("use --no-bf16 on this GPU")
    identity = dict(
        train=train.digest,
        validation=valid.digest,
        annotation=train.annotation,
        speaker=train.speaker,
        world=world,
        batch_size=a.batch_size,
        batch_frames=a.batch_frames,
        seed=a.seed,
        packed=bool(a.pack),
    )
    checkpoint = a.resume or a.init_hybrid
    state = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint else None
    if a.init_hybrid:
        cfg = Config(synth="pulse", fir_taps=a.fir_taps or 129)
    elif a.resume:
        cfg = Config(**state["config"])
    else:
        cfg = Config()
    torch.manual_seed(a.seed)
    net = TinyTTS(cfg)
    if a.init_hybrid:
        initialize_hybrid(net, state)
    net = net.to(device)
    net.dsp.fused = cfg.synth == "harmonic" and a.fused_harmonics and device.type == "cuda"
    fused_adamw = a.fused_adamw and device.type == "cuda"
    ema = deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        [
            dict(params=[p for p in net.parameters() if p.ndim >= 2], weight_decay=0.01),
            dict(params=[p for p in net.parameters() if p.ndim < 2], weight_decay=0.0),
        ],
        lr=a.learning_rate,
        fused=fused_adamw,
        betas=(0.9, 0.98),
    )
    # Keep optimizer state available across a pause in adversarial training.
    critics = critic_opt = ddp_critics = None
    if a.gan_start or (a.resume and state.get("critics") is not None):
        critics = Critics().to(device)
        critic_opt = torch.optim.AdamW(
            critics.parameters(), lr=a.critic_lr, betas=(0.8, 0.99), fused=fused_adamw
        )
    start = sampler_start = 0
    hybrid_from = None
    if state is not None:
        if (
            state["format"] != 1
            or (not a.init_hybrid and state["config"] != cfg.to_dict())
            or state["frontend"] != frontend_fingerprint()
        ):
            raise ValueError("incompatible resume data, global batch, model or seed")
        start = state["step"]
        hybrid_from = start if a.init_hybrid else state.get("hybrid_from")
        sampler_start = sampler_offset(state, identity, a.reset_sampler)
        if start >= a.steps:
            raise ValueError(f"--steps must exceed checkpoint step {start}")
        if a.resume:
            net.load_state_dict(state["model"])
            ema.load_state_dict(state["ema"])
            restore_optimizer(opt, state["optimizer"])
            if state["critics"] is not None:
                critics.load_state_dict(state["critics"])
                restore_optimizer(critic_opt, state["critic_optimizer"])
                for group in critic_opt.param_groups:
                    group["lr"] = a.critic_lr
        del state
    model = wrap(net)
    if a.gan_start:
        ddp_critics = wrap(critics)
    spectral = SpectralLoss(cfg).to(device)
    batches = Batches(
        train.lengths,
        a.batch_size,
        rank,
        world,
        a.seed,
        start - sampler_start,
        a.steps - sampler_start,
        a.batch_frames,
    )
    gpu_crops = a.gpu_crops and device.type == "cuda" and bool(a.pack)
    if a.pack:
        loader = Pack(a.pack, train).batches(batches, device, a.opus_batch_size, gpu_crops)
    else:
        loader = DataLoader(
            train,
            batch_sampler=batches,
            collate_fn=collate,
            num_workers=a.workers,
            pin_memory=device.type == "cuda",
            multiprocessing_context="spawn" if a.workers else None,
        )
    tracker = None
    if rank == 0:
        args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
        settings = dict(
            model=cfg.to_dict(),
            args=args,
            identity=identity,
            start_step=start,
            hybrid_from=hybrid_from,
            parameters=count_params(net),
            train_clips=len(train),
            val_clips=len(valid),
            bf16_active=amp,
            gpu_crops_active=gpu_crops,
            fused_harmonics_active=net.dsp.fused,
            fused_adamw_active=fused_adamw,
            steps_per_epoch=batches.per_epoch,
            sampler_start=sampler_start,
        )
        (out / "config.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False))
        print(json.dumps(settings, ensure_ascii=False), flush=True)
        if a.wandb:
            tracker = start_wandb(a, settings, resources)

    sums = {}
    reports = 0
    host = dict(frames=0, crop_samples=0, data_wait_seconds=0.0, utterances=0, gpu_crops=0)
    tick = time.monotonic()
    cpu_tick = time.process_time()
    iterator = iter(loader)
    profiler = None
    for step in range(start + 1, a.steps + 1):
        if a.profile_steps and step == start + 11:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if device.type == "cuda":
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            profiler = torch.profiler.profile(activities=activities)
            profiler.start()
        before = time.monotonic()
        b = next(iterator)
        host["data_wait_seconds"] += time.monotonic() - before
        # Per-step random crops and DSP noise restart independently of loader prefetch.
        seed = a.seed + step * world + rank
        torch.random.default_generator.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(seed)
        lr = lr_at(a, step)
        for group in opt.param_groups:
            group["lr"] = lr
        loss, stats, fake, real = acoustic_step(model, net, b, spectral, device, a.crop, amp)
        if a.gan_start and step >= a.gan_start:
            d = discriminator(ddp_critics(fake.detach(), real))
            update(critic_opt, critics, d)
            critics.requires_grad_(False)
            adv, fm = adversarial(critics(fake, real))
            critics.requires_grad_(True)
            loss = loss + 0.5 * adv + 2 * fm
            stats.update(discriminator=d, adversarial=adv, feature_matching=fm)
        norm = update(opt, net, loss)
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1.0 - a.ema)
        stats.update(loss=loss, grad_norm=norm)
        # Full phoneme/frame supervision and the shorter waveform crop have different costs.
        host["frames"] += int(b["frames"].sum())
        host["crop_samples"] += real.numel()
        host["utterances"] += len(b["frames"])
        if "pcm" in b:
            host["gpu_crops"] += len(b["frames"]) - len(b.get("raw_rows", ()))
        if profiler is not None and step == min(start + 10 + a.profile_steps, a.steps):
            profiler.stop()
            timing = profiler.key_averages()
            table = timing.table(sort_by="self_cpu_time_total", row_limit=25)
            if device.type == "cuda":
                table += "\n" + timing.table(sort_by="self_cuda_time_total", row_limit=25)
            path = out / f"profile-step-{step}-rank-{rank}.txt"
            path.write_text(table)
            profiler = None
        for key, x in stats.items():
            sums[key] = sums.get(key, 0.0) + x.detach()
        reports += 1
        save = (
            step % a.save_every == 0 or step == a.steps or bool(a.keep_every and step % a.keep_every == 0)
        )
        sample = bool(a.sample_every and step % a.sample_every == 0)
        if step % a.log_every and not save and not sample and step != a.gan_start - 1:
            continue
        # One host transfer per report. Include totals in the same collective.
        extra = [*host.values(), time.process_time() - cpu_tick]
        values = torch.cat((torch.stack(list(sums.values())), loss.new_tensor(extra)))
        if world > 1:
            dist.all_reduce(values)
        values = values.tolist()
        elapsed = time.monotonic() - tick
        report = {name: x / (reports * world) for name, x in zip(sums, values)}
        frames, samples, wait, utterances, gpu_count, cpu_seconds = values[len(sums) :]
        audio = frames * cfg.hop / cfg.sr
        report.update(
            step=step,
            learning_rate=round(lr, 10),
            steps_per_second=reports / elapsed,
            audio_seconds_per_second=audio / elapsed,
            crop_seconds_per_second=samples / cfg.sr / elapsed,
            data_wait_seconds=wait / (reports * world),
            batch_per_gpu=utterances / (reports * world),
            gpu_crop_fraction=gpu_count / utterances,
            cpu_seconds_per_1000_audio=1000 * cpu_seconds / audio,
        )
        if "discriminator" in report:
            report["critic_learning_rate"] = critic_opt.param_groups[0]["lr"]
        if rank == 0:
            if save:
                export = dict(
                    format=1,
                    config=cfg.to_dict(),
                    frontend=frontend_fingerprint(),
                    step=step,
                    ema=ema.state_dict(),
                    hybrid_from=hybrid_from,
                )
                full = dict(
                    **export,
                    identity=identity,
                    sampler_start=sampler_start,
                    model=net.state_dict(),
                    optimizer=opt.state_dict(),
                    critics=critics.state_dict() if critics else None,
                    critic_optimizer=critic_opt.state_dict() if critic_opt else None,
                )
                atomic_save(full, out / "last.pt")
                atomic_save(export, out / "inference.pt")
                if a.keep_every and step % a.keep_every == 0:
                    atomic_save(full, out / f"step-{step:08d}.pt")
                torch.manual_seed(a.seed)
                report.update(validate(ema, valid, spectral, device, a))
            if sample:
                torch.manual_seed(a.seed)
                sample_path = out / f"sample-{step:08d}.wav"
                sf.write(sample_path, speak(ema, a.prompt), cfg.sr)
            line = json.dumps(
                {k: round(v, 5) if not k.endswith("learning_rate") else v for k, v in report.items()},
                allow_nan=False,
            )
            with (out / "metrics.jsonl").open("a") as log:
                print(line, file=log)
            print(line, flush=True)
            if tracker is not None:
                if sample:
                    import wandb

                    report["odsluch"] = wandb.Audio(str(sample_path), caption=a.prompt)
                tracker.log(report)
        if save or sample:
            barrier()
        sums.clear()
        host = dict.fromkeys(host, 0)
        cpu_tick = time.process_time()
        reports = 0
        tick = time.monotonic()


def main():
    a = parse()
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    device = torch.device("cpu")
    if a.device == "cuda":
        if world > 1:
            # Allow P2P across the two NUMA nodes before NCCL initializes.
            os.environ["NCCL_P2P_LEVEL"] = "SYS"
            if rank == 0:
                print("NCCL_P2P_LEVEL=SYS", flush=True)
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
    if world > 1:
        if device.type == "cuda":
            dist.init_process_group("nccl", device_id=device)
        else:
            dist.init_process_group("gloo")
    try:
        with ExitStack() as resources:
            run(a, rank, world, device, resources)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
