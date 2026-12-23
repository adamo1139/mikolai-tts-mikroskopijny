"""Offline release checks with a synthetic run, no trained weights or network."""

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from mikroskopijny.infer import load, load_hf, speak
from mikroskopijny.model import Config, TinyTTS
from mikroskopijny.text import frontend_fingerprint


@unittest.skipUnless(find_spec("safetensors") and find_spec("huggingface_hub"), "install the hf extra")
class ReleaseTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        self.dest = self.run_dir / "release"
        self.identity = dict(world=8, speaker="poziomka", train="test")
        settings = dict(identity=self.identity, train_clips=12, val_clips=2, args=dict(gan_start=90000))
        (self.run_dir / "config.json").write_text(json.dumps(settings))
        torch.manual_seed(7)
        self.state = dict(
            format=1,
            config=Config().to_dict(),
            identity=self.identity,
            frontend=frontend_fingerprint(),
            ema=TinyTTS(Config()).state_dict(),
            model={},
            optimizer={"private": "do not export"},
        )

    def save(self, step, name):
        self.state["step"] = step
        torch.save(self.state, self.run_dir / name)

    def prepare(self, steps):
        from mikroskopijny.release import prepare

        prepare(self.run_dir, self.dest, steps, "test/tts", "a" * 40)

    def test_release(self):
        from huggingface_hub import ModelCard

        self.state["ema"]["dsp.theta"].fill_(0.25)
        self.save(120000, "step-00120000.pt")
        self.state["ema"]["dsp.theta"].fill_(0.75)
        self.save(150000, "last.pt")
        self.prepare([120000, 150000])
        public = self.dest / "hf"
        self.assertEqual(
            {p.name for p in public.iterdir()},
            {"README.md", "LICENSE", "probki", "model.safetensors", "config.json"},
        )
        self.assertEqual(len(list((self.dest / "checkpoints").glob("*.pt"))), 2)
        self.assertEqual(len(list((self.dest / "porownanie").glob("*.wav"))), 2)
        config = json.loads((public / "config.json").read_text())
        self.assertEqual(config["wsm"]["steps"], [120000, 150000])
        card = ModelCard.load(public / "README.md")
        self.assertEqual(card.data.pipeline_tag, "text-to-speech")
        self.assertNotIn("{{", card.content)
        self.assertIn("120 000, 150 000", card.content)
        samples = list((public / "probki").glob("*.wav"))
        self.assertEqual(len(samples), 6)
        for path in samples:
            self.assertIn(f"test/tts/resolve/main/probki/{path.name}", card.content)
            info = sf.info(path)
            self.assertEqual((info.channels, info.samplerate, info.subtype), (1, 24000, "PCM_16"))
        with patch("huggingface_hub.snapshot_download", return_value=str(public)) as fetch:
            model = load_hf("test/tts", revision="v1", local_files_only=True)
            fetch.assert_called_once_with(
                repo_id="test/tts",
                revision="v1",
                local_files_only=True,
                allow_patterns=["config.json", "model.safetensors"],
            )
        self.assertTrue((model.dsp.theta == 0.5).all())
        self.state["ema"]["dsp.theta"].fill_(0.5)
        self.save(150000, "average.pt")
        local = load(self.run_dir / "average.pt")
        text = "Pierwsze zdanie. Drugie zdanie. " * 50
        before = torch.get_rng_state()
        y = speak(model, text, seed=18)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        np.testing.assert_array_equal(y, speak(local, text, seed=18))
        self.assertEqual(y.dtype, np.float32)
        self.assertGreater(len(y), 24000)
        config["frontend"] = "bad"
        (public / "config.json").write_text(json.dumps(config))
        with self.assertRaisesRegex(ValueError, "frontend"):
            load(public)

    def test_pulse_export(self):
        from mikroskopijny.release import prepare

        cfg = Config(synth="pulse", fir_taps=129)
        settings = self.run_dir / "config.json"
        settings.write_text(json.dumps({**json.loads(settings.read_text()), "model": cfg.to_dict()}))
        self.state.update(config=cfg.to_dict(), ema=TinyTTS(cfg).state_dict(), hybrid_from=150000)
        self.save(180000, "last.pt")
        prepare(self.run_dir, self.dest, [180000], "test/hybrid", "a" * 40, hybrid=True)
        public = self.dest / "hf"
        self.assertEqual(load(public).cfg, cfg)
        card = (public / "README.md").read_text()
        self.assertIn("PulseMel", card)
        self.assertIn("98 950", card)
        self.assertIn("180 000", card)
        self.assertNotIn("WSM", card)
        self.assertEqual(
            (self.dest / "porownanie/export.wav").read_bytes(),
            (self.dest / "porownanie/ema-180000.wav").read_bytes(),
        )

    def test_reject_incomplete_or_incompatible_merge(self):
        self.save(120000, "step-00120000.pt")
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.prepare([120000, 120000])
        self.save(149000, "last.pt")
        with self.assertRaisesRegex(ValueError, "step"):
            self.prepare([120000, 150000])
        self.state["identity"] = dict(self.identity, train="other")
        self.save(150000, "last.pt")
        with self.assertRaisesRegex(ValueError, "identity"):
            self.prepare([120000, 150000])
        self.state["identity"] = self.identity
        self.state["ema"]["dsp.theta"][0] = torch.nan
        self.save(150000, "last.pt")
        with self.assertRaisesRegex(ValueError, "invalid EMA"):
            self.prepare([120000, 150000])
        self.assertFalse(self.dest.exists())
