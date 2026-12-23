"""PulseMel for Mikroskopijny 0.2. Pulse train adapted from tiny-voca (see NOTICE)."""

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def pulse_train(f0, sr, hop, limit=0.475):
    """Band-limited harmonic comb with a fractional last harmonic, as in Tyci Tyci."""
    frames = f0.shape[1]
    knots = f0.double().clamp_min(1.0).log()
    knots = torch.cat((knots, knots[:, -1:]), dim=1)
    position = torch.arange(frames * hop, device=f0.device, dtype=torch.float64) / hop
    low = position.floor().long()
    weight = position - low
    frequency = (knots[:, low] * (1 - weight) + knots[:, low + 1] * weight).exp()
    theta = (2 * math.pi * torch.cumsum(frequency / sr, dim=1)).remainder(2 * math.pi)
    harmonics = (limit * sr / frequency).clamp_min(1.0)
    whole = harmonics.floor()
    denominator = 2 * torch.sin(theta / 2)
    tiny = denominator.abs() < 1e-7
    core = torch.where(
        tiny, whole, torch.sin((whole + 0.5) * theta) / denominator.masked_fill(tiny, 1.0) - 0.5
    )
    wave = core + (harmonics - whole) * torch.cos((whole + 1) * theta)
    return (wave * torch.sqrt(2.0 / harmonics)).float()


class PulseMel(nn.Module):
    """One STFT grid for the comb and noise, with a shared inverse transform."""

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.fused = False
        self.register_buffer("win", torch.hann_window(c.n_fft), persistent=False)
        bins = 2595.0 * torch.log10(1.0 + torch.linspace(0, c.sr / 2, c.n_fft // 2 + 1) / 700.0)
        nyq = 2595 * math.log10(1 + c.sr / 1400.0)
        for name, count in (("harm_map", c.kh), ("noise_map", c.kn)):
            pos = bins / nyq * (count - 1)
            weights = (1 - (pos[:, None] - torch.arange(count)[None, :]).abs()).clamp_min(0)
            self.register_buffer(name, weights.T.contiguous(), persistent=False)
        fir = torch.zeros(c.fir_taps)
        fir[c.fir_taps // 2] = 1.0
        self.fir = nn.Parameter(fir)

    def forward(self, f0, voiced, logAh, logAn, noise=None):
        c = self.c
        f0 = f0.float()
        pulse = pulse_train(f0[:, :-1], c.sr, c.hop)
        gain = (0.475 * c.sr / (2 * f0)).sqrt() * voiced.float()
        if noise is None:
            noise = torch.randn_like(pulse)
        spectra = torch.stft(
            torch.cat([pulse, noise]), c.n_fft, c.hop, window=self.win, return_complex=True
        )
        harmonic, breath = spectra.chunk(2)
        a = (logAh.float() @ self.harm_map).exp() * gain[..., None]
        b = (logAn.float() @ self.noise_map).exp()
        y = torch.istft(
            harmonic * a.transpose(1, 2) + breath * b.transpose(1, 2),
            c.n_fft,
            c.hop,
            window=self.win,
            length=pulse.size(1),
        )
        # PyTorch's CPU conv1d may materialize a large sliding-window matrix.
        # NumPy correlation uses the same kernel orientation and center padding.
        if (
            not self.training
            and not torch.is_grad_enabled()
            and y.device.type == "cpu"
            and y.size(0) == 1
            and y.size(1) >= c.fir_taps
        ):
            return torch.from_numpy(np.correlate(y[0].numpy(), self.fir.detach().numpy(), mode="same"))[
                None
            ]
        return F.conv1d(y[:, None], self.fir.view(1, 1, -1), padding=c.fir_taps // 2).squeeze(1)
