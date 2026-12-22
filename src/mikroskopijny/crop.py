"""Resample just the selected crop of each mono Opus stream on the training GPU."""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from scipy.signal import firwin


@triton.jit
def _crop(pcm, offsets, starts, taps, wave, width, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    first = tl.load(offsets + row)
    stop = tl.load(offsets + row + 1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    center = first + 2 * (tl.load(starts + row) + i)
    acc = tl.full((BLOCK,), 0, tl.float32)
    # Fetch the 20-sample halo from the original clip, never a neighbour.
    for j in tl.static_range(41):
        src = center + j - 20
        x = tl.load(pcm + src, (src >= first) & (src < stop), other=0)
        acc += x.to(tl.float32) * tl.load(taps + j)
    out = tl.maximum(-1.0, tl.minimum(1.0, acc * (1.0 / 32768)))
    tl.store(wave + row * width + i, out, mask=i < width)


@lru_cache(maxsize=8)
def _taps(device):
    return torch.tensor(firwin(41, 0.5, window=("kaiser", 5.0)), dtype=torch.float32, device=device)


def pcm_crop(pcm, offsets, starts, width):
    out = torch.empty((len(starts), width), device=pcm.device, dtype=torch.float32)
    _crop[(triton.cdiv(width, 256), len(starts))](
        pcm, offsets, starts, _taps(pcm.device), out, width, BLOCK=256, enable_fp_fusion=False
    )
    return out
