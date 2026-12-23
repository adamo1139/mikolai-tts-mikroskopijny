import unittest

import torch

from mikroskopijny.model import Config, TinyTTS, count_params
from mikroskopijny.pulse import PulseMel
from mikroskopijny.text import frontend_fingerprint
from mikroskopijny.train import initialize_hybrid


class PulseTests(unittest.TestCase):
    def test_controls_and_fir_have_gradients(self):
        for taps in (65, 129, 257, 513):
            dsp = PulseMel(Config(synth="pulse", fir_taps=taps))
            a = torch.randn(2, 8, 40, requires_grad=True)
            b = torch.randn(2, 8, 24, requires_grad=True)
            y = dsp(torch.full((2, 8), 200.0), torch.ones(2, 8), a, b)
            self.assertEqual(y.shape, (2, 7 * 256))
            y.square().mean().backward()
            for v in (a, b, dsp.fir):
                self.assertTrue(torch.isfinite(v.grad).all())
                self.assertGreater(v.grad.abs().sum().item(), 0)
            self.assertGreater(dsp.fir.grad[0].abs().item(), 0)

    def test_centered_extension_and_cpu_path(self):
        base = TinyTTS(Config())
        base.dsp.fir.data.normal_(std=0.1)
        state = dict(
            format=1, config=Config().to_dict(), ema=base.state_dict(), frontend=frontend_fingerprint()
        )
        controls = (
            torch.full((1, 10), 178.0),
            torch.ones(1, 10),
            torch.randn(1, 10, 40),
            torch.randn(1, 10, 24),
            torch.randn(1, 9 * 256),
        )
        for taps in (65, 129, 257, 513):
            net = TinyTTS(Config(synth="pulse", fir_taps=taps))
            initialize_hybrid(net, state)
            self.assertEqual(count_params(net), 98821 + taps)
            torch.testing.assert_close(net.head.weight, base.head.weight)
            raw = net.dsp(*controls).detach()
            if taps == 65:
                reference = raw
            with torch.inference_mode():
                fast = net.eval().dsp(*controls)
            torch.testing.assert_close(raw, reference, rtol=1e-5, atol=2e-5)
            torch.testing.assert_close(raw, fast, rtol=1e-5, atol=2e-5)
