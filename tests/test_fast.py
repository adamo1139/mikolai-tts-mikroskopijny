"""Sampler tests and numerical checks with TRITON_INTERPRET=1 on CPU."""

import importlib.util
import os
import unittest

import numpy as np
import torch
from scipy.signal import resample_poly

from mikroskopijny.data import Batches
from mikroskopijny.model import HNSynth, Config
from mikroskopijny.packed import windows
from mikroskopijny.train import sampler_offset


class Sampling(unittest.TestCase):
    def test_dynamic(self):
        lengths = np.random.default_rng(42).integers(50, 3001, size=8192)

        def plan(rank, start=0):
            return Batches(lengths, 64, rank, 8, 41, start, 70, 40000)

        streams = [list(plan(i)) for i in range(8)]
        covered = set()
        for step, group in enumerate(zip(*streams)):
            self.assertEqual(len(set(map(len, group))), 1)
            for batch in group:
                self.assertTrue(0 < len(batch) <= 64)
                self.assertLessEqual(len(batch) * max(lengths[batch]), 40000)
                if step < plan(0).per_epoch:
                    self.assertTrue(covered.isdisjoint(batch))
                    covered.update(batch)
        self.assertEqual(len(covered), len(lengths))
        self.assertEqual(streams[2][37:], list(plan(2, 37)))
        groups = list(windows(streams[0], 1024))
        self.assertEqual([x for chunk in groups for x in chunk], streams[0])
        self.assertTrue(all(1024 <= sum(map(len, g)) < 1088 for g in groups[:-1]))

    def test_legacy_resume(self):
        old = dict(step=1000, identity=dict(batch_size=6, world=8, train="v1"))
        new = dict(batch_size=64, batch_frames=40000, world=8, train="v1")
        with self.assertRaises(ValueError):
            sampler_offset(old, new, False)
        self.assertEqual(sampler_offset(old, new, True), 1000)
        with self.assertRaises(ValueError):
            sampler_offset(old, dict(new, train="v2"), True)
        current = dict(step=2000, identity=new, sampler_start=1000)
        self.assertEqual(sampler_offset(current, new, False), 1000)


@unittest.skipUnless(
    os.getenv("TRITON_INTERPRET") == "1" and importlib.util.find_spec("triton"),
    "requires Triton in interpreter mode",
)
class Kernels(unittest.TestCase):
    def test_crop(self):
        from mikroskopijny.crop import pcm_crop

        rng = np.random.default_rng(42)
        clips = [rng.integers(-32768, 32768, n, dtype=np.int16) for n in [2000, 2359, 2011, 13000]]
        starts = [0, 200, 705, 6000]
        offsets = torch.tensor([0] + [len(s) for s in clips]).cumsum(0)
        actual = pcm_crop(torch.tensor(np.concatenate(clips)), offsets, torch.tensor(starts), 301)
        target = np.stack(
            [
                resample_poly(c.astype(np.float32) / 32768, 1, 2).clip(-1, 1)[start : start + 301]
                for start, c in zip(starts, clips)
            ]
        )
        np.testing.assert_allclose(actual.numpy(), target, atol=1e-6)

    def test_oscillator(self):
        torch.manual_seed(42)
        m = HNSynth(Config())
        with torch.no_grad():
            m.theta.normal_()
        hz = torch.rand(2, 5) * 400 + 100
        v = torch.ones_like(hz)
        ah = torch.randn(2, 5, 40, requires_grad=True) - 4
        an = torch.randn(2, 5, 24, requires_grad=True) - 4
        noise = torch.randn(2, 1024)
        w = torch.randn_like(noise)

        def grads():
            y = m(hz, v, ah, an, noise)
            return y, *torch.autograd.grad(y, (ah, an, m.theta, m.fir), w)

        ref = grads()
        m.fused = True
        torch.testing.assert_close(grads(), ref, rtol=1e-5, atol=1e-5)
