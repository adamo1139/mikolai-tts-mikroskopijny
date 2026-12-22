"""Read-only adapter for mikolai-tts-tyci pack.py format 1.

Each rank decodes a window of consecutive training batches in its own thread.
CUDA crops retain owned PCM16 buffers. The last window may be partial.
"""

import hashlib
import json
import mmap
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import numpy as np
import torch
from scipy.signal import resample_poly

from .data import collate

ENTRY = struct.Struct("<Q6Ii4I")


def windows(plan, target):
    """Keep local batches intact even with a variable number of utterances."""
    groups = []
    count = 0
    for batch in plan:
        groups.append(batch)
        count += len(batch)
        if count >= target:
            yield groups
            groups, count = [], 0
    if groups:
        yield groups


def init_worker(device):
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.set_stream(torch.cuda.Stream(device=device))


class Pack:
    def __init__(self, path, corpus):
        self.corpus = corpus
        meta = json.loads((path / "pack.json").read_text())
        source = meta["source"]
        idx = (path / "index.bin").read_bytes()
        if (
            not meta["complete"]
            or source["format"] != 1
            or source["manifest"] != corpus.digest
            or source["annotation"] != corpus.annotation
            or source["count"] != len(corpus)
            or meta["written"] != len(corpus)
            or len(idx) != len(corpus) * ENTRY.size
            or hashlib.sha256(idx).hexdigest() != meta["index_sha256"]
            or (path / "records.bin").stat().st_size != meta["size"]
        ):
            raise ValueError(f"incomplete, corrupt or incompatible pack: {path}")
        self.index = idx
        with (path / "records.bin").open("rb") as f:
            self.data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

    def read(self, i):
        offset, size, frames, n, speaker, width, count, gain, total, skip, end, crc = ENTRY.unpack_from(
            self.index, i * ENTRY.size
        )
        data = memoryview(self.data)[offset : offset + size]
        if len(data) != size or zlib.crc32(data) != crc or width not in (2, 4):
            raise ValueError(f"bad packed record {i}")
        row = self.corpus.row(i)
        if frames != row["frames"] or n != len(row["tokens"]) or speaker != 0:
            raise ValueError(f"packed labels differ at {i}")
        pro = np.frombuffer(data, dtype=f"<f{width}", count=3 * frames, offset=24 * n).reshape(frames, 3)
        pos = 24 * n + frames * 3 * width
        if not count:
            return row, pro, np.frombuffer(data, dtype="<f4", offset=pos)
        sizes = np.frombuffer(data, "<u4", count=count, offset=pos)
        packets = data[pos + count * 4 :]
        if not 0 <= skip < end <= total or sizes.sum() != len(packets):
            raise ValueError(f"bad Opus stream {i}")
        return row, pro, (packets, sizes, 1, gain, total, skip, end)

    def window(self, groups, device, gpu_crops):
        records = [self.read(i) for batch in groups for i in batch]
        streams = [stream for _, _, stream in records if isinstance(stream, tuple)]
        if device.type == "cuda" and streams:
            import cupy
            from opus_gpu._cuda import decode_group
            from opus_gpu._ogg import Stream

            # Both libraries use the worker's persistent, nonblocking stream.
            stream = torch.cuda.current_stream(device)
            with cupy.cuda.ExternalStream(stream.cuda_stream):
                decoded = list(
                    decode_group(
                        [Stream(*s) for s in streams],
                        [row["id"] for row, _, s in records if isinstance(s, tuple)],
                        output="cupy" if gpu_crops else "numpy",
                    )
                )
                batches = self.assemble(groups, records, decoded, gpu_crops)
                if gpu_crops:
                    # Finish the D2D copies before releasing the CuPy owners.
                    # Only the prefetch thread waits, once per window.
                    stream.synchronize()
                return batches
        return self.assemble(groups, records, [cpu_decode(s) for s in streams], False)

    def assemble(self, groups, records, decoded, gpu_crops):
        if len(decoded) != sum(isinstance(s, tuple) for _, _, s in records):
            raise ValueError("incomplete Opus decode")
        waves = iter(decoded)
        pending = iter(records)
        batches = []
        for group in groups:
            rows = list(islice(pending, len(group)))
            # When a record contains preconverted PCM, use a zero-length
            # entry in the decoder offset table and insert its float crop later.
            items, clips, lengths, raw, raw_rows = [], [], [], [], []
            for index, (row, pro, wave) in enumerate(rows):
                if isinstance(wave, tuple):
                    pcm = next(waves).reshape(-1)
                    if gpu_crops:
                        clip = torch.from_dlpack(pcm)
                        if clip.dtype != torch.int16 or not clip.is_contiguous():
                            raise ValueError("invalid PCM16 decoder output")
                        clips.append(clip)
                        lengths.append(clip.numel())
                        items.append(self.corpus.example(row, pro, samples=(clip.numel() + 1) // 2))
                        continue
                    wave = resample_poly(pcm.astype(np.float32) / 32768, 1, 2).clip(-1, 1)
                else:
                    wave = wave.copy()
                item = self.corpus.example(row, pro, wave)
                if gpu_crops:
                    lengths.append(0)
                    raw.append(item.pop("wave"))
                    raw_rows.append(index)
                items.append(item)
            batch = collate(items)
            if clips:
                # A batch owns its storage independently of the large decoder allocation.
                batch["pcm"] = torch.cat(clips)
                batch["offsets"] = torch.tensor([0] + lengths).cumsum(0)
                if raw:
                    batch["raw_rows"] = torch.tensor(raw_rows)
            if raw:
                batch["wave"] = torch.nn.utils.rnn.pad_sequence(raw, batch_first=True)
            batches.append(batch)
        return batches

    def batches(self, plan, device, decode_size, gpu_crops=False):
        chunks = windows(plan, decode_size)
        with ThreadPoolExecutor(
            1, thread_name_prefix="opus", initializer=init_worker, initargs=(device,)
        ) as pool:

            def submit():
                groups = next(chunks, None)
                if groups:
                    return pool.submit(self.window, groups, device, gpu_crops)

            job = submit()
            while job:
                ready = job.result()
                job = submit()
                for batch in ready:
                    if "pcm" in batch:
                        batch["pcm"].record_stream(torch.cuda.current_stream(device))
                    yield batch
                del ready


def cpu_decode(stream):
    """Use libopus via PyAV. Apply pre-skip and the end granule exactly once."""
    import av

    packets, sizes, channels, gain, total, skip, end = stream
    codec = av.CodecContext.create("libopus", "r")
    codec.extradata = struct.pack("<8sBBHIhB", b"OpusHead", 1, channels, 0, 48000, gain, 0)
    codec.sample_rate = 48000
    codec.layout = "mono"
    codec.format = "s16"
    decoded = []
    start = 0
    for size in sizes:
        stop = start + int(size)
        decoded.extend(
            frame.to_ndarray().reshape(-1) for frame in codec.decode(av.Packet(packets[start:stop]))
        )
        start = stop
    pcm = np.concatenate(decoded)
    if len(pcm) != total or pcm.dtype != np.int16:
        raise ValueError("unexpected libopus decoder output")
    return pcm[skip:end]
