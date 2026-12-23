"""Small CPU integration tests, no model downloads or private data required."""

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf
import torch

from mikroskopijny.data import ACOUSTIC, FRONT, Batches, Corpus, collate
from mikroskopijny.infer import load, speak
from mikroskopijny.losses import SpectralLoss, acoustic_step
from mikroskopijny.model import Config, TinyTTS, count_params
from mikroskopijny.packed import ENTRY, Pack
from mikroskopijny.text import PHONE_IDS, phonemize
from mikroskopijny.train import lr_at, main, parse, wrap


def fixture(d):
    (d / "annotations.json").write_text(
        json.dumps(dict(complete=True, acoustic_root=str(d), fingerprint="test"))
    )
    for name, texts in (
        ("train", ["Wypad na plażę.", "Morze.", "Cześć!", "Raz, dwa."]),
        ("val", ["Polska mowa."]),
    ):
        with (d / f"{name}.jsonl").open("w") as f:
            for i, text in enumerate(texts):
                key = f"{name}{i}"
                phones = phonemize(text)
                durations = [3 if t in PHONE_IDS else 0 for t in phones.ids]
                n = sum(durations)
                wave = (0.1 * np.sin(np.arange(n * 256 - 17) * 2 * np.pi * 200 / 24000)).astype("f4")
                sf.write(d / f"{key}.wav", wave, 24000, subtype="FLOAT")
                pro = np.zeros((n, 3), "f2")
                pro[2:-2, 1] = 1
                np.save(d / f"{key}.npy", pro)
                record = dict(
                    id=key,
                    frames=n,
                    speaker="test",
                    tokens=phones.ids,
                    stress=phones.stress,
                    durations=durations,
                    acoustic=ACOUSTIC,
                    frontend=FRONT,
                    annotation="test",
                    audio_path=str(d / f"{key}.wav"),
                    path=key + ".npy",
                )
                print(json.dumps(record), file=f)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        fixture(self.d)

    def test_sys_before_nccl_init(self):
        env = dict(WORLD_SIZE="8", RANK="7", LOCAL_RANK="7", NCCL_P2P_LEVEL="PHB")
        observed = []
        with (
            patch.dict(os.environ, env),
            patch.object(sys, "argv", ["train", "--train", "t", "--validation", "v", "--output", "o"]),
            patch("torch.cuda.set_device"),
            patch(
                "torch.distributed.init_process_group",
                side_effect=lambda backend, device_id: observed.append(
                    (backend, os.environ["NCCL_P2P_LEVEL"], str(device_id))
                ),
            ),
            patch("mikroskopijny.train.run"),
        ):
            main()
        self.assertEqual(observed, [("nccl", "SYS", "cuda:7")])

    def test_explicit_ddp_placement(self):
        # DDP with a device ID would also scatter the CPU-only lengths.
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("mikroskopijny.train.DistributedDataParallel") as ddp,
        ):
            wrap(TinyTTS(Config()))
            self.assertIsNone(ddp.call_args.kwargs["device_ids"])

    def test_learning_rate(self):
        args = ["train", "--train", "t", "--validation", "v", "--output", "o"]
        with patch.object(sys, "argv", args):
            a = parse()
        for step in (1, 2000, 90000, a.steps):
            self.assertEqual(lr_at(a, step), 0.001)
        with patch.object(sys, "argv", args + ["--lr-schedule", "cosine"]):
            a = parse()
        self.assertAlmostEqual(lr_at(a, 1), 0.001 / 2000)
        self.assertAlmostEqual(lr_at(a, 2000), 0.001)
        self.assertAlmostEqual(lr_at(a, a.steps), 0.00002)

    def test_wandb(self):
        out = self.d / "tracked"
        args = [
            "train",
            "--device",
            "cpu",
            "--train",
            str(self.d / "train.jsonl"),
            "--validation",
            str(self.d / "val.jsonl"),
            "--output",
            str(out),
            "--batch-size",
            "2",
            "--workers",
            "0",
            "--gan-start",
            "2",
            "--sample-every",
            "2",
            "--wandb",
            "mikolai",
            "--wandb-name",
            "test",
        ]
        sdk = MagicMock()
        tracker = sdk.init.return_value.__enter__.return_value
        tracker.id = "abc"
        with patch.dict(sys.modules, wandb=sdk), contextlib.redirect_stdout(io.StringIO()):
            with patch.object(sys, "argv", args + ["--steps", "1"]):
                main()
            self.assertIsNone(sdk.init.call_args.kwargs["id"])
            self.assertNotIn("critic_learning_rate", tracker.log.call_args.args[0])
            with patch.object(sys, "argv", args + ["--steps", "2", "--resume", str(out / "last.pt")]):
                main()
        self.assertEqual(sdk.init.call_args.kwargs["id"], "abc")
        self.assertEqual(sdk.init.call_args.kwargs["resume"], "allow")
        self.assertEqual(tracker.log.call_count, 2)
        report = tracker.log.call_args.args[0]
        self.assertEqual(report["step"], 2)
        self.assertEqual(report["learning_rate"], 0.001)
        self.assertEqual(report["critic_learning_rate"], 0.0002)
        self.assertIn("val_mel", report)
        self.assertIs(report["odsluch"], sdk.Audio.return_value)
        self.assertEqual(sdk.init.return_value.__exit__.call_count, 2)

    def test_batch_resume(self):
        def plan(rank, start):
            return list(Batches(np.arange(13), 2, rank, 2, 998, start, 11))

        both = [plan(rank, 0) for rank in [0, 1]]
        for x, y in zip(*both):
            self.assertEqual(len(set(x + y)), 4)
        self.assertEqual(both[1][5:], plan(1, 5))

    def test_gradients(self):
        c = Config()
        m = TinyTTS(c)
        self.assertEqual(count_params(m), 98966)
        data = Corpus(self.d / "train.jsonl")
        batch = collate([data[0], data[1]])
        self.assertTrue((batch["dur"] == 0).any())
        loss, stats, fake, real = acoustic_step(
            m, m, batch, SpectralLoss(c), torch.device("cpu"), 128, False
        )
        self.assertEqual(real.shape, fake.shape)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, p in m.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertGreater(m.dsp.fir.grad.norm(), 0)
        self.assertGreater(m.emb.weight.grad.norm(), 0)

    def test_bad_labels(self):
        path = self.d / "train.jsonl"
        row = json.loads(path.read_text().splitlines()[0])
        row["durations"][1] = 0
        path.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "durations"):
            Corpus(path)[0]

    @unittest.skipUnless(os.getenv("TRITON_INTERPRET") == "1", "requires Triton in interpreter mode")
    def test_mixed_pcm_targets(self):
        ds = Corpus(self.d / "train.jsonl")
        pack = Pack.__new__(Pack)
        pack.corpus = ds
        records, decoded = [], []
        for i in range(len(ds)):
            row = ds.row(i)
            pro = np.load(self.d / row["path"])
            wave = ds[i]["wave"].numpy()
            if i == 1:
                records.append((row, pro, wave))
            else:
                records.append((row, pro, ()))
                decoded.append(np.repeat((wave * 32768).astype("i2"), 2))
        ref = pack.assemble([[0, 1, 2], [3]], records, decoded, False)
        fast = pack.assemble([[0, 1, 2], [3]], records, decoded, True)
        net = TinyTTS(Config())
        spec = SpectralLoss(net.cfg)
        for batch, other in zip(ref, fast):

            def render(b):
                torch.manual_seed(7)
                return acoustic_step(net, net, b, spec, torch.device("cpu"), 5, False)[-1]

            torch.testing.assert_close(render(batch), render(other), rtol=0, atol=1e-6)

    def test_packed_fallback(self):
        ds = Corpus(self.d / "train.jsonl")
        data = bytearray()
        idx = bytearray()
        for i in range(len(ds)):
            row = ds.row(i)
            record = np.asarray([row[k] for k in ("tokens", "stress", "durations")], "<i8").tobytes()
            record += np.load(self.d / row["path"]).tobytes() + ds[i]["wave"].numpy().tobytes()
            idx += ENTRY.pack(
                len(data),
                len(record),
                row["frames"],
                len(row["tokens"]),
                0,
                2,
                0,
                0,
                0,
                0,
                0,
                zlib.crc32(record),
            )
            data += record
        (self.d / "records.bin").write_bytes(data)
        (self.d / "index.bin").write_bytes(idx)
        source = dict(format=1, manifest=ds.digest, annotation="test", count=len(ds))
        meta = dict(
            source=source,
            complete=True,
            written=len(ds),
            size=len(data),
            index_sha256=hashlib.sha256(idx).hexdigest(),
        )
        (self.d / "pack.json").write_text(json.dumps(meta))
        plan = Batches(ds.lengths, 2, 0, 1, 7, 0, 5)
        items = list(Pack(self.d, ds).batches(plan, torch.device("cpu"), 6))
        self.assertEqual(len(items), 5)
        for batch, indices in zip(items, plan):
            torch.testing.assert_close(batch["wave"], collate([ds[i] for i in indices])["wave"])
        data[-1] ^= 1
        (self.d / "records.bin").write_bytes(data)
        with self.assertRaisesRegex(ValueError, "bad packed"):
            Pack(self.d, ds).read(3)

    def test_training_resume(self):
        d = self.d

        def run(out, *args):
            cli = [
                "train",
                "--device",
                "cpu",
                "--train",
                str(d / "train.jsonl"),
                "--validation",
                str(d / "val.jsonl"),
                "--output",
                str(d / out),
                "--batch-size",
                "2",
                "--steps",
                "4",
                "--lr-schedule",
                "constant",
                "--gan-start",
                "2",
                "--save-every",
                "3",
                "--keep-every",
                "3",
                "--sample-every",
                "4",
                "--workers",
                "0",
                *args,
            ]
            with patch.object(sys, "argv", cli), contextlib.redirect_stdout(io.StringIO()):
                main()
            return torch.load(d / out / "last.pt", map_location="cpu", weights_only=True)

        a = run("a")
        b = run("b", "--resume", str(d / "a/step-00000003.pt"))
        for key in ("model", "ema", "critics", "optimizer", "critic_optimizer"):
            torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
        self.assertEqual(b["step"], 4)
        model = load(d / "b/inference.pt")
        audio = speak(model, "Wypad na plażę.")
        self.assertTrue(np.isfinite(audio).all())
        self.assertGreater(np.max(np.abs(audio)), 0)
        self.assertEqual(sf.info(d / "b/sample-00000004.wav").samplerate, 24000)
        last = json.loads((d / "b/metrics.jsonl").read_text().splitlines()[-1])
        self.assertGreater(last["audio_seconds_per_second"], last["crop_seconds_per_second"])
        self.assertGreater(last["crop_seconds_per_second"], 0)
        self.assertIn("val_mel", last)
        self.assertIn("adversarial", last)
        changed = run("c", "--resume", str(d / "a/step-00000003.pt"), "--reset-sampler", "--max-batch", "3")
        self.assertEqual(changed["sampler_start"], 3)
        self.assertEqual(changed["identity"]["batch_size"], 3)
        self.assertEqual(next(iter(changed["optimizer"]["state"].values()))["step"], 4)
        with self.assertRaises(FileExistsError):
            run("a")

        source = d / "a/last.pt"
        hybrid = run("hybrid", "--init-hybrid", str(source), "--steps", "6", "--fir-taps", "129")
        self.assertEqual(hybrid["step"], 6)
        self.assertEqual(hybrid["config"]["synth"], "pulse")
        self.assertNotIn("dsp.theta", hybrid["model"])
        self.assertEqual(hybrid["model"]["dsp.fir"].numel(), 129)
        self.assertEqual(next(iter(hybrid["optimizer"]["state"].values()))["step"], 2)
        hybrid_model = load(d / "hybrid/inference.pt")
        self.assertEqual(count_params(hybrid_model), 98950)
        self.assertTrue(np.isfinite(speak(hybrid_model, "Wypad na plażę.")).all())
        run("branch", "--init-hybrid", str(source), "--steps", "5", "--fir-taps", "129")
        resumed = run("branch", "--resume", str(d / "branch/last.pt"), "--steps", "6")
        for key in ("model", "ema", "optimizer", "critics", "critic_optimizer"):
            torch.testing.assert_close(hybrid[key], resumed[key], atol=0, rtol=0)
