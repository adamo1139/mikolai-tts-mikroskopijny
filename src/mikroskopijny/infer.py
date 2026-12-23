"""Render Polish speech on CPU from a local checkpoint, an export or a Hub repo."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .model import Config, TinyTTS
from .text import PHONE_IDS, frontend_fingerprint, phonemize
from .wymowa.symbols import PUNCTUATION, SP


def load(path):
    """Load a trusted local training checkpoint (.pt) or a safetensors export directory."""
    path = Path(path)
    if path.is_dir():
        from safetensors.torch import load_file

        state = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if state["model_type"] != "mikroskopijny":
            raise ValueError("unexpected model_type")
        state["config"]["dec_dil"] = tuple(state["config"]["dec_dil"])
        if state["config"] not in [
            Config().to_dict(),
            *(Config(synth="pulse", fir_taps=k).to_dict() for k in (65, 129, 257, 513)),
        ]:
            raise ValueError("unsupported model configuration")
        weights = load_file(path / "model.safetensors", device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
        weights = state["ema"]
    if state["format"] != 1 or state["frontend"] != frontend_fingerprint():
        raise ValueError("incompatible checkpoint or Polish frontend")
    model = TinyTTS(Config(**state["config"]))
    model.load_state_dict(weights, strict=True)
    if any(not p.isfinite().all() for p in model.parameters()):
        raise ValueError("nonfinite model weights")
    return model.eval()


def load_hf(repo_id, *, revision="main", local_files_only=False):
    """Fetch only the configuration and generator weights from the same Hub snapshot."""
    from huggingface_hub import snapshot_download

    return load(
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            allow_patterns=["config.json", "model.safetensors"],
            local_files_only=local_files_only,
        )
    )


def _chunks(phones, limit=240):
    """Keep short prompts intact. Split long ones after normalization, between words."""
    start, end = 1, len(phones) - 1
    while start < end:
        stop = end
        if end - start > limit:
            for separators in ((".", "!", "?", "…"), PUNCTUATION, (SP,)):
                stop = next(
                    (i + 1 for i in range(start + limit - 1, start, -1) if phones.symbols[i] in separators),
                    None,
                )
                if stop is not None:
                    break
            if stop is None:
                raise ValueError("word too long to synthesize")
        right = stop - int(phones.symbols[stop - 1] == SP)
        if not any(t in PHONE_IDS for t in phones.ids[start:right]):
            start = stop
            continue
        yield (
            (phones.ids[0], *phones.ids[start:right], phones.ids[-1]),
            (0, *phones.stress[start:right], 0),
        )
        start = stop


@torch.inference_mode()
def speak(model, text, speed=1.0, *, seed=None):
    """Return mono float32 samples. An explicit seed affects only this utterance."""
    phones = phonemize(text)
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
    parts = []
    for ids, stress in _chunks(phones):
        y = model.infer(
            torch.tensor([ids], device=device),
            torch.tensor([stress], device=device),
            speed,
            generator=rng,
        )
        if not torch.isfinite(y).all():
            raise ValueError("nonfinite audio")
        parts.append(y.cpu().numpy())
    wav = np.concatenate(parts)
    wav /= max(1.0, float(np.abs(wav).max()))
    return wav


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, help="Local .pt file or export directory")
    source.add_argument("--repo", help="Hugging Face model ID")
    parser.add_argument("--revision", default="main")
    prompt = parser.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--text")
    prompt.add_argument("--text-file", type=Path, help="UTF-8 text file")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model = load(args.model) if args.model else load_hf(args.repo, revision=args.revision)
    text = args.text if args.text is not None else args.text_file.read_text(encoding="utf-8")
    sf.write(args.output, speak(model, text, args.speed, seed=args.seed), model.cfg.sr)


if __name__ == "__main__":
    main()
