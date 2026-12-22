"""Render Polish text with an exported EMA model or a full checkpoint."""

import argparse
from pathlib import Path

import soundfile as sf
import torch

from .model import Config, TinyTTS
from .text import frontend_fingerprint, phonemize


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["format"] != 1 or state["frontend"] != frontend_fingerprint():
        raise ValueError("incompatible checkpoint")
    model = TinyTTS(Config(**state["config"]))
    model.load_state_dict(state["ema"])
    return model.eval()


@torch.inference_mode()
def speak(model, text, speed=1.0):
    phones = phonemize(text)
    device = next(model.parameters()).device
    y = model.infer(
        torch.tensor([phones.ids], device=device), torch.tensor([phones.stress], device=device), speed
    )
    if not torch.isfinite(y).all():
        raise ValueError("nonfinite audio")
    return (y / y.abs().max().clamp_min(1.0)).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()
    model = load(args.model)
    torch.manual_seed(args.seed)
    sf.write(args.output, speak(model, args.text, args.speed), model.cfg.sr)


if __name__ == "__main__":
    main()
