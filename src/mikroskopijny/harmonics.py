"""Fused training oscillator for supervised (constant) phase, 80 harmonics and 256-sample hops."""

import torch
import triton
import triton.language as tl


@triton.jit
def _render(amp, phase, theta, y, frames):
    # 32 consecutive samples never cross a 256-sample hop.
    row = tl.program_id(1)
    t = tl.program_id(0) * 32 + tl.arange(0, 32)
    k = tl.arange(0, 128)
    i = row * frames * 256 + t
    base = (row * (frames + 1) + tl.program_id(0) // 8) * 80 + k
    a = tl.load(amp + base, k < 80, 0.0)
    b = tl.load(amp + base + 80, k < 80, 0.0)
    u = (t % 256) * (1.0 / 256)
    value = (1.0 - u[:, None]) * a[None, :] + u[:, None] * b[None, :]
    angle = tl.load(phase + i)[:, None] * (k[None, :] + 1) + tl.load(theta + k, k < 80, 0.0)[None, :]
    tl.store(y + i, tl.sum(value * tl.sin(angle), axis=1))


@triton.jit
def _partials(amp, phase, theta, grad, left, right, angle_grad, frames):
    # One writer per (clip, hop, harmonic). Reduce adjacent contributions
    # afterwards instead of atomically adding every sample to its endpoints.
    hop = tl.program_id(0)
    row = tl.program_id(1)
    k = tl.program_id(2) * 8 + tl.arange(0, 8)
    t = tl.arange(0, 256)
    i = (row * frames + hop) * 256 + t
    base = (row * (frames + 1) + hop) * 80 + k
    a = tl.load(amp + base)
    b = tl.load(amp + base + 80)
    u = t * (1.0 / 256)
    value = (1.0 - u[:, None]) * a[None, :] + u[:, None] * b[None, :]
    angle = tl.load(phase + i)[:, None] * (k[None, :] + 1) + tl.load(theta + k)[None, :]
    upstream = tl.load(grad + i)[:, None]
    d = upstream * tl.sin(angle)
    dst = (row * frames + hop) * 80 + k
    tl.store(left + dst, tl.sum(d * (1.0 - u[:, None]), axis=0))
    tl.store(right + dst, tl.sum(d * u[:, None], axis=0))
    tl.store(angle_grad + dst, tl.sum(upstream * value * tl.cos(angle), axis=0))


class Oscillator(torch.autograd.Function):
    @staticmethod
    def forward(ctx, amp, phase, theta):
        batch, points, count = amp.shape
        n = points - 1
        if count != 80 or phase.shape != (batch, n * 256) or theta.shape != (80,) or phase.requires_grad:
            raise ValueError("fused oscillator requires fixed phase, hop 256 and 80 harmonics")
        amp, phase, theta = amp.contiguous(), phase.contiguous(), theta.contiguous()
        ctx.save_for_backward(amp, phase, theta)
        y = torch.empty_like(phase)
        _render[(n * 8, batch)](amp, phase, theta, y, n)
        return y

    @staticmethod
    def backward(ctx, grad):
        amp, phase, theta = ctx.saved_tensors
        batch, points, count = amp.shape
        n = points - 1
        left, right, angles = amp.new_empty((3, batch, n, count)).unbind()
        _partials[(n, batch, 10)](amp, phase, theta, grad.contiguous(), left, right, angles, n)
        da = torch.empty_like(amp)
        da[:, :-1] = left
        da[:, -1] = right[:, -1]
        da[:, 1:-1] += right[:, :-1]
        return da, None, angles.sum((0, 1))
