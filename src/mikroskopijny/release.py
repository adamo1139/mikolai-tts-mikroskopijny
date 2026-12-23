"""Prepare the Polish Poziomka release locally from one training run. No upload."""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile as sf
import torch
from safetensors.torch import save_file

from .infer import load, speak
from .model import Config, TinyTTS, count_params
from .text import frontend_fingerprint

ROOT = Path(__file__).resolve().parents[2]
REPO = "cpral/MikolAI-Mikroskopijny-0.1-Polish-PL-TTS"
STEPS = (120000, 130000, 140000, 150000)
PROMPT = (
    "Wypad na plażę. Na plaży są same parawany, bez ludzi. Morze jest bardzo niespokojne i fale są ogromne."
)


def merge(run, steps, private, identity, cfg):
    """Average only EMA generator weights, retaining private copies of the input files."""
    if (
        len(steps) < (1 if cfg.synth == "pulse" else 2)
        or sorted(set(steps)) != list(steps)
        or steps[0] <= 0
    ):
        raise ValueError("use at least two distinct positive steps in increasing order")
    sums = {k: torch.zeros_like(v, dtype=torch.float64) for k, v in TinyTTS(cfg).state_dict().items()}
    for step in steps:
        path = run / f"step-{step:08d}.pt"
        if not path.exists() and step == steps[-1]:
            path = run / "last.pt"
        copy = private / f"step-{step:08d}.pt"
        shutil.copyfile(path, copy)
        state = torch.load(copy, map_location="cpu", weights_only=True, mmap=True)
        if state["step"] != step or state["identity"] != identity:
            raise ValueError(f"{path}: unexpected step or training identity")
        if (
            state["format"] != 1
            or state["config"] != cfg.to_dict()
            or (cfg.synth == "pulse" and state.get("hybrid_from") != 150000)
            or state["frontend"] != frontend_fingerprint()
        ):
            raise ValueError(f"{path}: incompatible config or frontend")
        if state["ema"].keys() != sums.keys():
            raise ValueError(f"{path}: unexpected EMA keys")
        for key, total in sums.items():
            value = state["ema"][key]
            if (
                value.shape != total.shape
                or value.dtype != torch.float32
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"{path}: invalid EMA tensor {key}")
            total.add_(value)
        print(f"EMA {step} OK", flush=True)
        del state
    return {k: (v / len(steps)).float() for k, v in sums.items()}


def render(model, text, path):
    wav = speak(model, text, seed=42)
    if abs(wav).max() < 1 / 32768:
        raise ValueError(f"{path.name}: silent output")
    sf.write(path, wav, model.cfg.sr, subtype="PCM_16")


def prepare(run, output, steps, repo, revision, *, hybrid=False):
    if output.exists():
        raise FileExistsError(output)
    settings = json.loads((run / "config.json").read_text(encoding="utf-8"))
    identity = settings["identity"]
    cfg = Config()
    if hybrid:
        if len(steps) != 1 or steps[0] <= 150000 or repo == REPO:
            raise ValueError("use one fine-tuned EMA after 150k and a separate 0.2 repository")
        cfg = Config(synth="pulse", fir_taps=settings["model"]["fir_taps"])
    if (
        identity["speaker"] != "poziomka"
        or identity["world"] != 8
        or (not hybrid and settings["args"]["gan_start"] != 90000)
    ):
        raise ValueError("run settings disagree with the Poziomka model card")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "stage"
        private, public = stage / "checkpoints", stage / "hf"
        private.mkdir(parents=True)
        weights = merge(run, steps, private, identity, cfg)
        samples = public / "probki"
        samples.mkdir(parents=True)
        metadata = dict(
            format=1,
            model_type="mikroskopijny",
            config=cfg.to_dict(),
            frontend=frontend_fingerprint(),
            sampling_rate=Config().sr,
            language="pl",
            speaker=identity["speaker"],
            code_revision=revision,
        )
        if hybrid:
            metadata.update(step=steps[0], source="ema", hybrid_from=150000)
        else:
            metadata["wsm"] = dict(source="ema", steps=list(steps), weighting="uniform")
        (public / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        path = public / "model.safetensors"
        save_file(weights, path, metadata={"format": "pt"})
        model = load(public)
        if count_params(model) != (98821 + cfg.fir_taps if hybrid else 98966):
            raise ValueError("parameter count disagrees with the model card")
        shutil.copyfile(ROOT / "hf/LICENSE", public / "LICENSE")
        card = (ROOT / "hf/README.md").read_text(encoding="utf-8")
        values = dict(
            version="0.2" if hybrid else "0.1",
            parameters=f"{count_params(model):_}".replace("_", " "),
            engine=(
                f"Syntezator PulseMel generuje ciąg impulsów na podstawie wysokości głosu. Filtruje impulsy i szum na wspólnej siatce STFT, a po syntezie stosuje filtr FIR o {cfg.fir_taps} współczynnikach."
                if hybrid
                else "Syntezator sumuje do 80 składowych harmonicznych i dodaje filtrowany szum."
            ),
            origin=(
                "Trening hybrydy rozpoczęto od wag EMA z kroku 150 000. Po zmianie syntezatora dotrenowano cały generator na tym samym zbiorze. Udostępnione wagi to EMA z kroku **"
                + f"{steps[0]:_}".replace("_", " ")
                + "**."
                if hybrid
                else "Wagi do syntezy powstały przez uśrednienie wag EMA generatora z kroków **"
                + ", ".join(f"{step:_}".replace("_", " ") for step in steps)
                + "**. Każdy checkpoint miał taki sam udział w średniej (WSM)."
            ),
            repo=repo,
            revision=revision,
            size=f"{path.stat().st_size / 1024:.1f}".replace(".", ","),
            train=f"{settings['train_clips']:_}".replace("_", " "),
            validation=str(settings["val_clips"]),
        )
        card = re.sub(r"{{(\w+)}}", lambda m: values[m[1]], card)
        rows = re.findall(r'^\| ([^|]+) \| <audio [^>]+/probki/([\w-]+\.wav)"', card, re.M)
        if not rows or len(set(name for _, name in rows)) != card.count("<audio "):
            raise ValueError("invalid or duplicate sample links in model card")
        for text, name in rows:
            render(model, text, samples / name)
        (public / "README.md").write_text(card, encoding="utf-8")

        comparison = stage / "porownanie"
        comparison.mkdir()
        latest = load(private / f"step-{steps[-1]:08d}.pt")
        render(latest, PROMPT, comparison / f"ema-{steps[-1]}.wav")
        render(model, PROMPT, comparison / ("export.wav" if hybrid else "wsm.wav"))
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New directory outside the checkout")
    parser.add_argument("--repo")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--steps", nargs="+", type=int)
    group.add_argument("--hybrid-step", type=int, help="Export one fine-tuned EMA as 0.2")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not (ROOT / "hf/README.md").exists():
        parser.error("run from a Git checkout with PYTHONPATH=$PWD/src")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--", "src", "hf", "pyproject.toml"], cwd=ROOT
    ):
        parser.error("commit changes to the code and template before pinning a revision")
    hybrid = args.hybrid_step is not None
    args.repo = args.repo or (REPO.replace("-0.1-", "-0.2-") if hybrid else REPO)
    steps = [args.hybrid_step] if hybrid else (args.steps or STEPS)
    prepare(args.run, args.output, steps, args.repo, revision, hybrid=hybrid)
    print(f"Porównanie: {args.output / 'porownanie'}")
    print(f"Paczka dla {args.repo}: {args.output / 'hf'} (lokalnie)")


if __name__ == "__main__":
    main()
