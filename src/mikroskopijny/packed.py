"""Read-only adapter for mikolai-tts-tyci pack.py format 1.

Each rank decodes a window of consecutive training batches in its own thread.
Only host arrays cross the thread boundary. The last window may be partial.
"""

import hashlib
import json
import mmap
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

import numpy as np
from scipy.signal import resample_poly

from .data import collate

ENTRY = struct.Struct("<Q6Ii4I")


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

    def window(self, groups, device):
        records = [self.read(i) for batch in groups for i in batch]
        streams = [stream for _, _, stream in records if isinstance(stream, tuple)]
        if device.type == "cuda" and streams:
            import cupy
            from opus_gpu._cuda import decode_group
            from opus_gpu._ogg import Stream

            with cupy.cuda.Device(device.index), cupy.cuda.Stream(non_blocking=True):
                decoded = list(
                    decode_group(
                        [Stream(*s) for s in streams],
                        [row["id"] for row, _, s in records if isinstance(s, tuple)],
                        output="numpy",
                    )
                )
        else:
            decoded = [cpu_decode(s) for s in streams]
        if len(decoded) != len(streams):
            raise ValueError("incomplete Opus decode")
        waves = iter(decoded)
        items = []
        for row, pro, wave in records:
            if isinstance(wave, tuple):
                pcm = next(waves).reshape(-1).astype(np.float32) / 32768
                wave = resample_poly(pcm, 1, 2).clip(-1, 1)
            else:
                wave = wave.copy()
            items.append(self.corpus.example(row, pro, wave))
        it = iter(items)
        return [collate(list(islice(it, len(group)))) for group in groups]

    def batches(self, plan, device, decode_size):
        batch_iter = iter(plan)
        width = max(1, decode_size // plan.batch)
        with ThreadPoolExecutor(1, thread_name_prefix="opus") as pool:

            def submit():
                groups = list(islice(batch_iter, width))
                if groups:
                    return pool.submit(self.window, groups, device)

            job = submit()
            while job:
                ready = job.result()
                job = submit()
                yield from ready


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
