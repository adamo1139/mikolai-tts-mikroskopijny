"""Frame supervision and waveform objectives. DSP runs outside autocast."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .model import hz2mel


def mean(x, weight):
    return (x * weight).sum() / weight.sum().clamp_min(1)


def spectrum(x, window):
    n = window.numel()
    return torch.stft(
        x.float(),
        n,
        hop_length=n // 4,
        window=window,
        pad_mode="constant",
        return_complex=True,
    ).abs()


class SpectralLoss(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.sizes = (256, 512, 1024, 2048)
        for n in self.sizes:
            self.register_buffer(f"win{n}", torch.hann_window(n), persistent=False)
        bins = hz2mel(torch.linspace(0, c.sr / 2, c.n_fft // 2 + 1))
        centers = torch.linspace(0, bins[-1], c.n_mels + 2)
        bands = (1 - (bins[None, :] - centers[1:-1, None]).abs() / centers[1]).clamp_min(0)
        self.register_buffer("mel", bands / bands.sum(1, keepdim=True).clamp_min(1e-6))

    def forward(self, fake, real):
        stft = 0
        joined = torch.cat([fake, real])
        for n in self.sizes:
            a, b = spectrum(joined, getattr(self, f"win{n}")).chunk(2)
            sc = (a - b).norm(dim=(1, 2)) / b.norm(dim=(1, 2)).clamp_min(1.0)
            stft = stft + sc.mean() + F.l1_loss((a + 1e-4).log(), (b + 1e-4).log())
            if n == 1024:
                mel = F.l1_loss((self.mel @ a + 1e-5).log(), (self.mel @ b + 1e-5).log())
        return stft / 4, mel


def acoustic_step(model, net, batch, spectral, device, crop, bf16):
    b = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "lens_cpu"}
    cfg = net.cfg
    length = b["pitch"].size(1)
    valid = torch.arange(length, device=device)[None, :] < b["frames"][:, None]
    tokens = b["ids"] != 0
    audible = b["dur"] > 0
    offset = math.log(200) - cfg.f0_mean
    pitch = (b["pitch"] + offset) / cfg.f0_std
    token_pitch = (b["token_pitch"] + offset) / cfg.f0_std * audible
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        out = model(
            b["ids"], b["stress"], batch["lens_cpu"], b["dur"], token_pitch, length, valid[:, None].float()
        )
    duration = mean((out["logd"] - b["dur"].log1p()).square(), tokens)
    token = mean((out["pit"] - token_pitch).square(), audible)
    err = (out["f0n"] - pitch).abs()
    f0 = mean(err, valid * (0.2 + 0.8 * b["voiced"]))
    voice = mean(F.binary_cross_entropy_with_logits(out["vuv"], b["voiced"], reduction="none"), valid)
    # The DSP requires C+1 controls to render C hops. Never supervise padding.
    size = min(crop, int(batch["frames"].min()) - 1)
    starts = (torch.rand(len(valid), device=device) * (b["frames"] - size)).long()
    rows = torch.arange(len(valid), device=device)[:, None]
    idx = starts[:, None] + torch.arange(size + 1, device=device)
    if "pcm" in b:
        from .crop import pcm_crop

        real = pcm_crop(b["pcm"], b["offsets"], starts * cfg.hop, size * cfg.hop)
        if "raw_rows" in b:
            raw_starts = starts.index_select(0, b["raw_rows"]) * cfg.hop
            raw_idx = raw_starts[:, None] + torch.arange(size * cfg.hop, device=device)
            real.index_copy_(0, b["raw_rows"], b["wave"].gather(1, raw_idx))
    else:
        real = b["wave"][rows, starts[:, None] * cfg.hop + torch.arange(size * cfg.hop, device=device)]
    hz = (b["pitch"][rows, idx].exp() * 200).clamp(50, 600)
    fake = net.dsp(hz, b["voiced"][rows, idx], out["logAh"][rows, idx], out["logAn"][rows, idx])
    stft, mel = spectral(fake, real)
    loss = duration + token + 2 * f0 + 0.5 * voice + stft + 2 * mel
    stats = dict(
        duration=duration,
        token_pitch=token,
        f0=f0,
        voicing=voice,
        stft=stft,
        mel=mel,
        pitch_semitones=mean(err, valid * b["voiced"]) * cfg.f0_std * 12 / math.log(2),
        voicing_accuracy=mean(((out["vuv"] > 0) == b["voiced"]).float(), valid),
        base_loss=loss,
    )
    return loss, stats, fake, real


class Critics(nn.Module):
    """Three training-only patch discriminators over log STFT magnitudes."""

    def __init__(self):
        super().__init__()
        self.sizes = (512, 1024, 2048)
        for n in self.sizes:
            self.register_buffer(f"win{n}", torch.hann_window(n), persistent=False)
        self.nets = nn.ModuleList(
            nn.ModuleList(
                [
                    nn.Conv2d(1, 16, 5, (2, 1), 2),
                    nn.Conv2d(16, 32, 5, (2, 2), 2),
                    nn.Conv2d(32, 64, 5, (2, 2), 2),
                    nn.Conv2d(64, 64, 3, (2, 1), 1),
                    nn.Conv2d(64, 1, 3, padding=1),
                ]
            )
            for _ in self.sizes
        )

    def forward(self, fake, real):
        wave = torch.cat([fake, real])
        outs = []
        for n, net in zip(self.sizes, self.nets):
            x = (spectrum(wave, getattr(self, f"win{n}")) + 1e-4).log().unsqueeze(1)
            features = []
            for layer in net:
                x = layer(x)
                if layer is not net[-1]:
                    x = F.leaky_relu(x, 0.2)
                features.append(x.chunk(2))
            outs.append(features)
        return outs


def discriminator(outs):
    return torch.stack(
        [f.square().mean() + (r - 1).square().mean() for f, r in (o[-1] for o in outs)]
    ).mean()


def adversarial(outs):
    adv = torch.stack([(o[-1][0] - 1).square().mean() for o in outs]).mean()
    fm = torch.stack([F.l1_loss(f, r.detach()) for o in outs for f, r in o[:-1]]).mean()
    return adv, fm
