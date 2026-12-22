"""Read Tyci alignment manifests without caching the corpus in every rank."""

import hashlib
import json
import math
import mmap
import os
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.nn.utils.rnn import pad_sequence

from .text import PHONE_IDS, SYMBOLS, frontend_fingerprint

FRONT = frontend_fingerprint()
ACOUSTIC = hashlib.sha256(
    json.dumps(
        dict(
            sample_rate=24000,
            hop=256,
            n_fft=1024,
            n_mels=80,
            f0_min=50.0,
            f0_max=600.0,
            feature_version=2,
            pitch_reference_hz=200,
            log_floor=1e-5,
        ),
        sort_keys=True,
    ).encode()
).hexdigest()


class Corpus:
    def __init__(self, path, root=None, index_dir=None):
        self.path = Path(path)
        meta = json.loads((self.path.parent / "annotations.json").read_text())
        if not meta["complete"]:
            raise ValueError("unfinished annotation run")
        self.annotation = meta["fingerprint"]
        self.root = Path(root or meta["acoustic_root"]).resolve()
        with self.path.open("rb") as f:
            self.digest = hashlib.file_digest(f, "sha256").hexdigest()
        cache = Path(index_dir) / f"{self.digest}.npy" if index_dir else None
        if cache and cache.exists():
            self.index = np.load(cache, mmap_mode="r")
        else:
            rows = []
            offset = 0
            with self.path.open("rb") as src:
                for line in src:
                    if line.strip():
                        row = json.loads(line)
                        rows.append((offset, row["frames"]))
                    offset += len(line)
            if not rows:
                raise ValueError(f"empty corpus {path}")
            self.index = np.asarray(rows, dtype=np.int64)
            if cache:
                tmp = cache.with_suffix(f".{os.getpid()}.tmp")
                with tmp.open("wb") as stream:
                    np.save(stream, self.index)
                tmp.replace(cache)
        self.lengths = self.index[:, 1]
        self.file = None
        self.speaker = self.row(0)["speaker"]

    def __len__(self):
        return len(self.index)

    def row(self, i):
        if self.file is None:
            with self.path.open("rb") as stream:
                self.file = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        start = int(self.index[i, 0])
        end = self.file.find(b"\n", start)
        return json.loads(self.file[start : end if end >= 0 else len(self.file)])

    def __getstate__(self):
        return dict(self.__dict__, file=None)

    def __getitem__(self, i):
        row = self.row(i)
        path = (self.root / row["path"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"invalid features path {path}")
        if path.suffix == ".npy":
            pro = np.load(path, allow_pickle=False)
            wave, sr = sf.read(row["audio_path"], dtype="float32")
            if wave.ndim == 2:
                wave = wave.mean(axis=1)
            if sr != 24000:
                gcd = math.gcd(sr, 24000)
                wave = resample_poly(wave, 24000 // gcd, sr // gcd)
            wave = wave.clip(-1, 1)
        else:
            data = torch.load(path, map_location="cpu", weights_only=True)
            pro, wave = data["prosody"].numpy(), data["wave"].numpy()
        return self.example(row, pro, wave)

    def example(self, row, pro, wave=None, *, samples=None):
        n = row["frames"]
        ids, stress, dur = (row[k] for k in ("tokens", "stress", "durations"))
        if (
            row["frontend"] != FRONT
            or row["acoustic"] != ACOUSTIC
            or row["annotation"] != self.annotation
            or row["speaker"] != self.speaker
        ):
            raise ValueError(f"incompatible annotations or speaker: {row['id']}")
        if not (
            len(ids) == len(dur) == len(stress)
            and 0 < len(ids) <= 1024
            and 5 <= n <= 3000
            and all(0 < t < len(SYMBOLS) for t in ids)
            and all(0 <= s <= 2 for s in stress)
            and sum(dur) == n
            and all(d >= int(t in PHONE_IDS) for t, d in zip(ids, dur))
        ):
            raise ValueError(f"invalid token durations or stress: {row['id']}")
        if wave is not None:
            if wave.ndim != 1 or not np.isfinite(wave).all():
                raise ValueError(f"invalid waveform: {row['id']}")
            samples = len(wave)
        if (
            pro.shape != (n, 3)
            or samples is None
            or not 0 <= n * 256 - samples < 256
            or not np.isfinite(pro).all()
        ):
            raise ValueError(f"invalid audio/prosody: {row['id']}")
        # Tyci stores ln(F0/200). Interpolate unvoiced spans in log space.
        voiced = (pro[:, 1] > 0.5).astype(np.float32)
        active = np.flatnonzero(voiced)
        pitch = np.interp(np.arange(n), active, pro[active, 0]) if active.size else np.zeros(n)
        pitch = pitch.astype(np.float32)
        # Repeated offsets give an empty interval for an optional, silent token.
        boundaries = np.r_[0, np.cumsum(dur)]
        sums = np.diff(np.r_[0.0, pitch.cumsum(dtype=np.float64)][boundaries])
        token_pitch = (sums / np.maximum(dur, 1)).astype(np.float32)
        item = dict(
            ids=torch.tensor(ids),
            stress=torch.tensor(stress),
            dur=torch.tensor(dur),
            pitch=torch.from_numpy(pitch),
            voiced=torch.from_numpy(voiced),
            token_pitch=torch.from_numpy(token_pitch),
        )
        if wave is not None:
            item["wave"] = torch.from_numpy(wave.astype(np.float32, copy=False))
        return item


def collate(items):
    result = {k: pad_sequence([x[k] for x in items], batch_first=True) for k in items[0]}
    result["lens_cpu"] = torch.tensor([len(x["ids"]) for x in items])
    result["frames"] = torch.tensor([len(x["pitch"]) for x in items])
    return result


class Batches:
    """Every rank takes a disjoint slice of the same shuffled global batch."""

    def __init__(self, lengths, batch, rank, world, seed, start, stop, frame_budget=0):
        self.lengths, self.batch, self.rank, self.world = lengths, batch, rank, world
        self.seed, self.start, self.stop = seed, start, stop
        self.cuts = None
        if frame_budget:
            if max(lengths) > frame_budget:
                raise ValueError("frame budget smaller than the longest recording")
            # A stable histogram makes the number of steps independent of epoch.
            # Randomize within 32-frame bands, then shuffle the global batches.
            self.bands = np.minimum((np.asarray(lengths) + 31) // 32 * 32, frame_budget)
            widths = np.sort(self.bands)[::-1]
            self.cuts = [0]
            while len(lengths) - self.cuts[-1] >= world:
                i = self.cuts[-1]
                count = min(batch, frame_budget // int(widths[i]), (len(lengths) - i) // world)
                self.cuts.append(i + world * count)
            self.per_epoch = len(self.cuts) - 1
        else:
            self.per_epoch = len(lengths) // (batch * world)
        if self.per_epoch < 1:
            raise ValueError("training split smaller than one global batch")

    def __iter__(self):
        size = self.batch * self.world
        step = self.start
        while step < self.stop:
            epoch, within = divmod(step, self.per_epoch)
            rng = np.random.default_rng(self.seed + epoch)
            if self.cuts is not None:
                order = rng.permutation(len(self.lengths))
                indices = order[np.argsort(-self.bands[order], kind="stable")]
                for i in rng.permutation(self.per_epoch)[within:]:
                    yield indices[self.cuts[i] + self.rank : self.cuts[i + 1] : self.world].tolist()
                    step += 1
                    if step >= self.stop:
                        return
                continue
            indices = rng.permutation(len(self.lengths))[: self.per_epoch * size]
            # Shuffle locally across 32 global batches, then group similar lengths.
            for pos in range(0, len(indices), size * 32):
                pool = indices[pos : pos + size * 32]
                pool[:] = pool[np.argsort(self.lengths[pool])]
            groups = indices.reshape(-1, size)
            for i in rng.permutation(self.per_epoch)[within:]:
                yield groups[i, self.rank :: self.world].tolist()
                step += 1
                if step >= self.stop:
                    return
