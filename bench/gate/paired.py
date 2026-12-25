"""Benchmark gate: a candidate build against a stored reference of the baseline build, or paired with it.

    python bench/gate/paired.py data [--data DIR]
    python bench/gate/paired.py reference --python PYTHON --out DIR [--runs 15] [--label REV] [--workloads ...]
    python bench/gate/paired.py check --reference DIR --candidate PYTHON [--runs 5] [--drift-runs 2]
        [--baseline PYTHON] [--out DIR] [--workloads ...]
    python bench/gate/paired.py run --baseline PYTHON --candidate PYTHON --out OUT [--pairs 10] [--workloads ...]
        [--baseline-harness PAIRED_PY] [--baseline-data DIR] [--baseline-tokens DIR] [--baseline-tokens-small DIR]
    python bench/gate/paired.py report OUT [MORE ...]
    python bench/gate/paired.py trace --baseline PYTHON --candidate PYTHON --out OUT [--workloads ...] [--perf-stat]
        [--baseline-harness PAIRED_PY] [--baseline-data DIR] [--baseline-tokens DIR] [--baseline-tokens-small DIR]
        [--max-events N]

`bench/gate/README.md` says when to use which command, and which workloads exercise each shared module.

`data` makes the synthetic datasets (deterministic: the same bytes on every run) and indexes the image folder in
place. The token workloads read `bench/tokens/corpus.py`'s corpora (`--tokens`, `--tokens-small`), warm.

Every command takes Python interpreters, each with a forebay build installed (one virtual environment per
build), and runs each measurement in a fresh process of that interpreter. A run times delivery for `--seconds`
(and at least 10 batches) after 10 warm-up batches and records:

- the throughput (samples per second over the timed window, the GPU work included: the window ends with a
  device synchronisation);
- the time to the first batch, from building the pipeline;
- the p95 and p99 of the time the loop waited in `next()`;
- the peak device memory of the process (NVML) and the peak resident pinned host memory (CUDA's host mappings in
  `/proc/self/smaps`), sampled every 0.5 s;
- the bytes the lanes' IO schedulers read, and the bytes the process read through system calls (`rchar`), in
  total and per delivered sample;
- the CPU time of the process (every thread, user and system) per sample over the timed window;
- the failed samples the batches of the timed window report (`batch["failures"]`).

Every run is confined to the CPUs that share CPU 0's last-level cache (`gate_cpus`; part of the machine's
fingerprint): spread over several caches, the host-bound workloads move by up to 15% from run to run.

`reference` measures one build: per workload a discarded warm run, then `--runs` runs. It stores the runs
(`runs.jsonl`) and `summary.json`: per workload the median throughput, a bootstrap 95% interval of that median, the
run-to-run coefficient of variation and the medians of the other measures, with the machine's fingerprint (GPU and
driver, kernel, CPU model and governor, memory), the build's identity (a hash of its installed package) and the
harness's (a hash of the measurement code, and one per workload of its pipeline). Rerun into the same directory, it
completes the workloads that have fewer runs.

`check` runs the candidate `--runs` times per workload, interleaved with `--drift-runs` fresh runs of the
reference's build, after a discarded warm run. It refuses a verdict (DRIFT) when the fresh baseline median is further
from the stored one than the workload's drift tolerance (`drift_tolerance`: at least 2%, wider for a workload whose
stored runs vary more), or when the machine, the baseline build or the harness differs from the reference's.
Otherwise the ratio is the candidate's median over the stored median, with a bootstrap 95% interval that resamples
both: `pass` when the ratio and the interval's lower bound are at least 0.98, `pass?` when only the ratio is, `FAIL`
below. It prints the other measures' medians beside the stored ones and marks those more than 10% worse. Exit
status: 3 on any DRIFT, else 1 on any FAIL, else 2 on any `pass?` (escalate: it prints the `run` command), else 0.

`run` takes two builds and alternates them: each workload first runs once per build to warm the page cache
(discarded), then `--pairs` times per build; pair `i` runs the baseline first when `i` is even and the candidate
first when it is odd.

`trace` runs each workload once per build under `forebay.trace` (a fresh process each, `run`'s warm-up and
seconds) and prints, per span name and thread kind, the time per delivered sample in each build side by side, sorted
by the change; `--perf-stat` adds perf stat's instructions, cycles, branches and branch misses of the delivery loop
per sample. It finds which stage a slower workload spends its time in.

`report` prints, per workload, the candidate/baseline throughput ratio with a 95% confidence interval from the
paired log-ratios (Student's t, and a bootstrap of the pairs' mean), and the medians of the other measures for
each build. The gate passes a workload when the ratio is at least 0.98 (within 2%: a rebuild of the same code moves
some workloads by about 1%); a pass whose interval's lower bound is under 0.98 is marked `pass?`, worth a second
run when the medians of the other measures moved too. Runs of the same builds in several directories
(`report OUT MORE ...`) are pooled.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import platform
import random
import shlex
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
SCRATCH = Path.home() / ".cache" / "claude-scratch"
WORKLOADS = ["tokens", "tokens-packed", "tensor-raw", "tensor-fbzc", "fields", "image", "image-fields", "fields-lists",
             "tensor-lists", "audio-budget", "audio-replace", "patches", "patches-replace", "image-tensor", "vlm",
             "zarr", "npy", "pointcloud", "video", "image-window", "image-rule", "image-augment", "image-geometric",
             "image-kernel", "tensor-offsets", "image-pack", "image-cpu", "tensor-cpu", "audio-cpu", "patches-cpu",
             "video-cpu", "tensor-replace", "video-replace", "npy-replace"]
#: Workloads left out of the default list (run them by name with --workloads). image-replace: the baseline build
#: (2723510) fails it (two of its corrupt JPEGs break off inside the header, and a CPU decode thread that met one
#: failed every later image or never returned); builds after 2723510 run it, so measure it on the candidate alone with
#: `one`, never with the baseline build (`run`, `check`, `reference`). About 0.1% of its samples fail, not 1%:
#: garbage entropy-coded data decodes without an error unless a crop's rows reach the end of the data.
NEW = ["image-replace"]
GATE = 0.98
#: The smallest drift tolerance: `check` gives a verdict while the fresh baseline median is within
#: `drift_tolerance` of the stored median, which is at least this and wider for workloads whose runs vary more.
DRIFT = 0.02
#: The normal quantile of the drift test (two-sided 99%): a stable baseline crosses the noise term about once in 100.
DRIFT_Z = 2.576
#: How much worse (relative) another measure may get before `check` marks it.
WORSE = 0.10
#: The version of the measurement: bump it when a recorded figure changes meaning.
HARNESS = 2

# ------------------------------------------------------------------------------------------- data


def make_data(data: Path, images: Path) -> None:
    """The synthetic tensor and field datasets, and the image folder's index (nothing copied)."""
    import forebay
    import numpy as np
    from forebay import writer

    data.mkdir(parents=True, exist_ok=True)
    rows, group = 16384, 1024
    if not (data / "tensor-raw" / "_forebay").exists():
        # (float16 latents of 4 x 64 x 64, noise: 32 KiB a row, 512 MiB)
        schema = {"latent": writer.Tensor(forebay.DType.FLOAT16, (4, 64, 64))}

        def raw() -> Iterator[dict[str, Any]]:
            for g in range(rows // group):
                rng = np.random.default_rng(g)
                yield {"latent": list(rng.standard_normal((group, 4, 64, 64), np.float32).astype(np.float16))}

        writer.write(str(data / "tensor-raw"), schema, raw(), group_rows=group)
    if not (data / "tensor-offsets" / "_forebay").exists():
        # (tensor-raw's latents with a float32 (7,) action per row, in a column named "offsets" (the batch key the
        # gate's schedule records), and an episode of 128 rows)
        schema = {"latent": writer.Tensor(forebay.DType.FLOAT16, (4, 64, 64)), "offsets": writer.List(np.float32),
                  "episode": np.int64}
        actions = np.random.default_rng(5).standard_normal((rows, 7)).astype(np.float32)

        def acted() -> Iterator[dict[str, Any]]:
            for g in range(rows // group):
                rng = np.random.default_rng(g)
                yield {"latent": list(rng.standard_normal((group, 4, 64, 64), np.float32).astype(np.float16)),
                       "offsets": actions[g * group:(g + 1) * group].tolist(),
                       "episode": (np.arange(g * group, (g + 1) * group) // 128).tolist()}

        writer.write(str(data / "tensor-offsets"), schema, acted(), group_rows=group)
    if not (data / "tensor-fbzc" / "_forebay").exists():
        # (smooth float16 fields of 4 x 64 x 64, quantised: compress about 3x with the byte-shuffle filter)
        schema = {"latent": writer.Tensor(forebay.DType.FLOAT16, (4, 64, 64), codec=forebay.Codec.FBZC)}
        y, x = np.mgrid[0:64, 0:64].astype(np.float32) / 64

        def smooth() -> Iterator[dict[str, Any]]:
            for g in range(rows // group):
                rng = np.random.default_rng(1000 + g)
                f = rng.uniform(1, 4, (group, 4, 1, 1)).astype(np.float32)
                v = np.sin(f * 6.28 * x + rng.uniform(0, 6.28, (group, 4, 1, 1))) * np.cos(f * 3.14 * y)
                yield {"latent": list((np.round(v * 64) / 64).astype(np.float16))}

        writer.write(str(data / "tensor-fbzc"), schema, smooth(), group_rows=group)
    if not (data / "fields" / "_forebay").exists():
        # (1 Mi rows of an int64 id, an int32 label, a float32 weight and a bool)
        n = 1 << 20
        schema = {"t": writer.Blob(), "uid": np.int64, "label": np.int32, "weight": np.float32, "flag": np.bool_}

        def cols() -> Iterator[dict[str, Any]]:
            for a in range(0, n, 65536):
                rng = np.random.default_rng(a)
                k = min(65536, n - a)
                yield {"t": [b""] * k, "uid": (2**40 + np.arange(a, a + k)).tolist(),
                       "label": rng.integers(0, 1000, k).astype(np.int32).tolist(),
                       "weight": rng.random(k, np.float32).tolist(), "flag": (rng.random(k) < 0.5).tolist()}

        writer.write(str(data / "fields"), schema, cols(), group_rows=65536)
    if not (data / "lists" / "_forebay").exists():
        # (1 Mi rows of an int64 id, a list of 0 to 7 int64 ids and a float32 (16,) tensor)
        n = 1 << 20
        schema = {"t": writer.Tensor(forebay.DType.FLOAT32, (16,)), "uid": np.int64, "hist": writer.List(np.int64)}

        def lists() -> Iterator[dict[str, Any]]:
            for a in range(0, n, 65536):
                rng = np.random.default_rng(a)
                k = min(65536, n - a)
                lens = rng.integers(0, 8, k)
                yield {"t": list(rng.standard_normal((k, 16), np.float32)), "uid": (2**40 + np.arange(a, a + k)).tolist(),
                       "hist": [(2**50 + rng.integers(0, 1 << 30, m)).tolist() for m in lens]}

        writer.write(str(data / "lists"), schema, lists(), group_rows=65536)
    if not (data / "audio" / "ds" / "_forebay").exists():
        # (2000 WAV clips of 1 to 8 s of 16 kHz noise, about 290 MB, indexed in place)
        import wave

        (data / "audio").mkdir(exist_ok=True)
        rng = np.random.default_rng(7)
        paths, seconds = [], []
        for i in range(2000):
            p = data / "audio" / f"{i:04d}.wav"
            k = int(16000 * rng.uniform(1, 8))
            with wave.open(str(p), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes((rng.standard_normal(k) * 3000).astype("<i2").tobytes())
            paths.append(str(p))
            seconds.append(k / 16000)
        forebay.index.table(str(data / "audio" / "ds"), {"audio": paths, "duration": seconds,
                                                          "label": [i % 10 for i in range(2000)]},
                            file_columns={"audio": forebay.index.File()})
    if not (data / "audio-replace" / "ds" / "_forebay").exists():
        # (the audio clips in place, every 50th replaced by a file of the same size that does not decode)
        import wave

        (data / "audio-replace").mkdir(exist_ok=True)
        paths, seconds = [], []
        for i in range(2000):
            p = data / "audio" / f"{i:04d}.wav"
            with wave.open(str(p), "rb") as w:
                seconds.append(w.getnframes() / w.getframerate())
            if i % 50 == 7:
                bad = data / "audio-replace" / f"{i:04d}.wav"
                bad.write_bytes((b"RIFF" + bytes(range(256)) * (p.stat().st_size // 256 + 1))[:p.stat().st_size])
                p = bad
            paths.append(str(p))
        forebay.index.table(str(data / "audio-replace" / "ds"), {"audio": paths, "duration": seconds,
                                                                  "label": [i % 10 for i in range(2000)]},
                            file_columns={"audio": forebay.index.File()})
    if not (data / "volumes" / "_forebay").exists():
        # (32 int16 volumes of 128^3, smooth values and a labelled sphere, in chunks of 32^3; about 130 MB raw)
        def volumes() -> Iterator[tuple[Any, Any, str]]:
            z, y, x = np.meshgrid(*(np.arange(128),) * 3, indexing="ij")
            sphere = ((z - 64) ** 2 + (y - 64) ** 2 + (x - 64) ** 2 < 40**2).astype(np.uint8)
            for i in range(32):
                rng = np.random.default_rng(100 + i)
                v = 200 * np.sin(z / (9 + i % 5)) * np.cos(x / 11) + rng.normal(0, 4, (128, 128, 128))
                yield v.astype(np.int16), sphere, f"case{i}"

        forebay.ingest.volumes(str(data / "volumes"), volumes(), chunk=32)
    if not (data / "image" / "_forebay").exists():
        forebay.index.files(str(data / "image"), str(images / "**" / "*.JPEG"), fields_from_path=forebay.index.IMAGE_FOLDER)
    if not (data / "image-tensor" / "ds" / "_forebay").exists():
        # (the image folder's files in place, each with a float32 (16,) tensor in a file of its own)
        jpegs = sorted(str(p) for p in images.glob("**/*.JPEG"))
        (data / "image-tensor" / "t").mkdir(parents=True, exist_ok=True)
        ts = []
        for i in range(len(jpegs)):
            t = data / "image-tensor" / "t" / f"{i:05d}.f32"
            t.write_bytes(np.full(16, i, np.float32).tobytes())
            ts.append(str(t))
        forebay.index.table(str(data / "image-tensor" / "ds"), {"image": jpegs, "t": ts},
                            file_columns={"image": forebay.index.File(), "t": forebay.index.File()})
    _make_decoded(data)
    _make_video(data)
    _make_images(data, images)
    _make_failing(data, images)
    _make_optional(data, images)
    print("data ready in", data)


def _ply_bytes(points: Any, intensity: Any) -> bytes:
    """A binary little-endian PLY file of float32 x, y, z and intensity per vertex."""
    import numpy as np

    head = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\nproperty float x\n"
            "property float y\nproperty float z\nproperty float intensity\nend_header\n")
    return head.encode() + np.concatenate([points, intensity[:, None]], 1).astype("<f4").tobytes()


def _make_decoded(data: Path) -> None:
    """The decoder lanes' datasets: .npy blobs and PLY point clouds, each row beside a label."""
    import numpy as np
    from forebay import writer

    if not (data / "npy-rows" / "_forebay").exists():
        # (65536 rows, each a float32 array of 8 to 64 rows of 16 stored as its raw rows, the kind (None, 16): about
        # 150 MB)
        n, group = 65536, 4096

        def arrays() -> Iterator[dict[str, Any]]:
            for g in range(n // group):
                rng = np.random.default_rng(2000 + g)
                lens = rng.integers(8, 65, group)
                yield {"emb": [rng.standard_normal((int(k), 16), np.float32) for k in lens],
                       "label": (np.arange(g * group, (g + 1) * group) % 1000).tolist()}

        writer.write(str(data / "npy-rows"), {"emb": writer.Tensor(np.float32, (None, 16)), "label": np.int64},
                     arrays(), group_rows=group)
    if not (data / "pointcloud" / "_forebay").exists():
        # (2048 clouds of 1024 to 8192 points with an intensity each, in binary PLY: about 150 MB)
        n, group = 2048, 256

        def clouds() -> Iterator[dict[str, Any]]:
            for g in range(n // group):
                rng = np.random.default_rng(3000 + g)
                lens = rng.integers(1024, 8193, group)
                yield {"cloud": [_ply_bytes(rng.uniform(-50, 50, (int(k), 3)).astype(np.float32),
                                            rng.random(int(k), np.float32)) for k in lens],
                       "label": (np.arange(g * group, (g + 1) * group) % 40).tolist()}

        writer.write(str(data / "pointcloud"), {"cloud": writer.Blob(), "label": np.int64}, clouds(),
                     group_rows=group)


def _make_video(data: Path) -> None:
    """The video dataset: synthetic H.264 clips made by ffmpeg, indexed in place (when ffmpeg is installed)."""
    import shutil

    import forebay

    if shutil.which("ffmpeg") is None or (data / "video" / "ds" / "_forebay").exists():
        return
    # (100 clips of 160 frames at 256 x 256 and 25 fps, a keyframe every 32 frames: ffmpeg's moving test pattern, its
    # hue turned per clip, encoded by libx264 on one thread so that the same ffmpeg makes the same bytes)
    clips = data / "video" / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    for i in range(100):
        pattern = f"testsrc2=size=256x256:rate=25,hue=h={i * 7}"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", pattern, "-frames:v", "160",
                        "-c:v", "libx264", "-threads", "1", "-g", "32", "-pix_fmt", "yuv420p",
                        "-fflags", "+bitexact", "-flags:v", "+bitexact", str(clips / f"{i:02d}.mp4")], check=True)
    forebay.index.files(str(data / "video" / "ds"), str(clips / "*.mp4"), column="media")


def _jpegs(images: Path) -> list[Path]:
    return sorted(images.glob("**/*.JPEG"))


def _make_images(data: Path, images: Path) -> None:
    """The image folder as a labelled table (by class directory) and as a JPEG pack, nothing decoded."""
    import forebay
    from forebay import writer

    jpegs = _jpegs(images)
    classes = sorted({p.parent.name for p in jpegs})
    if not (data / "image-labelled" / "_forebay").exists():
        # (the image folder's files in place, each labelled by its class directory: 10 classes)
        forebay.index.table(str(data / "image-labelled"), {"image": [str(p) for p in jpegs],
                                                           "label": [classes.index(p.parent.name) for p in jpegs]},
                            file_columns={"image": forebay.index.File()})
    if not (data / "pack" / "images.idx").exists():
        # (the image folder's JPEGs back to back in images.pack, in a random order fixed by the seed; the pack's
        # root is the directory of the class directories)
        writer.build_pack(str(data / "pack"), str(jpegs[0].parent.parent), shuffle_seed=0)


def _make_failing(data: Path, images: Path) -> None:
    """The datasets of the failure workloads: about 1% of the samples fail to decode, at fixed rows."""
    import forebay
    import numpy as np
    from forebay import writer

    def bad(size: int) -> bytes:  # (bytes no decoder reads, of the given size)
        return (bytes(range(256)) * (size // 256 + 1))[:size]

    jpegs = _jpegs(images)
    classes = sorted({p.parent.name for p in jpegs})
    if not (data / "image-replace" / "ds" / "_forebay").exists():
        # (the labelled image table with every 100th JPEG replaced by a file of the same size, its header intact and
        # its entropy-coded data garbage)
        (data / "image-replace").mkdir(exist_ok=True)
        paths = []
        for i, p in enumerate(jpegs):
            if i % 100 == 37:
                b = p.read_bytes()
                q = data / "image-replace" / f"{i:05d}.JPEG"
                q.write_bytes(b[:len(b) // 8] + bad(len(b) - len(b) // 8))
                p = q
            paths.append(str(p))
        labels = [classes.index(p.parent.name) for p in jpegs]
        forebay.index.table(str(data / "image-replace" / "ds"), {"image": paths, "label": labels},
                            file_columns={"image": forebay.index.File()})
    if not (data / "tensor-replace" / "ds" / "_forebay").exists():
        # (a float32 (16,) tensor per file, one file per image of the folder, every 100th file 4 bytes short)
        (data / "tensor-replace" / "t").mkdir(parents=True, exist_ok=True)
        ts = []
        for i in range(len(jpegs)):
            t = data / "tensor-replace" / "t" / f"{i:05d}.f32"
            v = np.full(16, i, np.float32).tobytes()
            t.write_bytes(v[:-4] if i % 100 == 37 else v)
            ts.append(str(t))
        forebay.index.table(str(data / "tensor-replace" / "ds"), {"t": ts}, file_columns={"t": forebay.index.File()})
    if not (data / "npy-rows-replace" / "_forebay").exists():
        # (16384 rows of npy's arrays, every 100th blob cut by 4 bytes: not whole rows)
        from forebay.kinds import Kind

        n, group = 16384, 4096

        def arrays() -> Iterator[dict[str, Any]]:
            for g in range(n // group):
                rng = np.random.default_rng(2000 + g)
                lens = rng.integers(8, 65, group)
                blobs = [rng.standard_normal((int(k), 16), np.float32).tobytes() for k in lens]
                yield {"emb": [b[:-4] if (g * group + j) % 100 == 37 else b for j, b in enumerate(blobs)],
                       "label": (np.arange(g * group, (g + 1) * group) % 1000).tolist()}

        writer.write(str(data / "npy-rows-replace"), {"emb": writer.Blob(), "label": np.int64}, arrays(),
                     group_rows=group, kinds={"emb": Kind(forebay.Codec.RAW, dtype=forebay.DType.FLOAT32,
                                                          shape=(None, 16))})


def _make_optional(data: Path, images: Path) -> None:
    """The datasets that need optional libraries, each when its library is installed."""
    import importlib.util

    import forebay
    import numpy as np

    if importlib.util.find_spec("zarr") and not (data / "zarr" / "index" / "_forebay").exists():
        # (one float32 array of 730 x 181 x 360 in chunks of 24 x 91 x 90, Zstandard; overlapping 24 x 64 x 64 windows)
        import zarr

        store = data / "zarr" / "store.zarr"
        if not (store / "t2m" / "zarr.json").exists():
            root = zarr.open_group(str(store), mode="w", zarr_format=3)
            a = root.create_array("t2m", shape=(730, 181, 360), chunks=(24, 91, 90), dtype="float32",
                                  dimension_names=("time", "lat", "lon"))
            rng = np.random.default_rng(0)
            for t0 in range(0, 730, 24):
                k = min(24, 730 - t0)
                a[t0:t0 + k] = (288 + rng.normal(0, 0.5, (k, 181, 360))).astype(np.float32)
        forebay.index.zarr(str(data / "zarr" / "index"), str(store), "t2m")
    if importlib.util.find_spec("transformers") and not (data / "vlm" / "ds" / "_forebay").exists():
        # (512 conversations with 0, 1 or 2 of the image folder's images, SmolVLM's processor)
        jpegs = sorted(str(p) for p in images.glob("**/*.JPEG"))
        (data / "vlm").mkdir(parents=True, exist_ok=True)
        with open(data / "vlm" / "chat.jsonl", "w") as f:
            for i in range(512):
                k = i % 3
                content = [{"type": "image"}] * k + [{"type": "text", "text": "Describe the images."}]
                f.write(json.dumps({"messages": [{"role": "user", "content": content},
                                                 {"role": "assistant", "content": [{"type": "text", "text": "Two."}]}],
                                    "images": [jpegs[(2 * i + j) % len(jpegs)] for j in range(k)]}) + "\n")
        forebay.ingest.tokenize(str(data / "vlm" / "ds"), str(data / "vlm" / "chat.jsonl"),
                               "HuggingFaceTB/SmolVLM-256M-Instruct", column=forebay.ingest.Chat(images="images"))


# ------------------------------------------------------------------------------------------- workloads
#
# Each workload's pipeline is a function of its own: its source's hash is part of the reference's fingerprint, so a
# changed workload refuses comparison with numbers measured before the change. Every workload runs on the baseline
# build too: use only API that the baseline has.

#: A workload's pipeline from its name, the data directory and the two token corpora.
Builder = Callable[[str, Path, Path, Path], Any]
PIPELINES: dict[str, Builder] = {}


def _workload(*names: str) -> Callable[[Builder], Builder]:
    def register(f: Builder) -> Builder:
        for n in names:
            PIPELINES[n] = f
        return f

    return register


@_workload("tokens")
def _tokens(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (docs/guides/language-models.md's table: Shuffle.GLOBAL, seq_len 2048, batches of 32, int64 on the host)
    plan = forebay.Plan(forebay.Dataset(str(tokens / "megatron")), global_batch_size=32, seed=0,
                        units=forebay.TokenWindows(2048))
    return forebay.Pipeline(plan, forebay.Tokens()).to_numpy()


@_workload("tokens-packed")
def _tokens_packed(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    plan = forebay.Plan(forebay.Dataset(str(tokens_small / "megatron")), global_batch_size=32, seed=0,
                        units=forebay.TokenWindows(1023, packing=forebay.DocumentPacking()))
    return forebay.Pipeline(plan, forebay.Tokens()).to_numpy()


@_workload("tensor-raw", "tensor-fbzc")
def _tensor(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    plan = forebay.Plan(forebay.Dataset(str(data / name)), global_batch_size=256, seed=0)
    return forebay.Pipeline(plan, forebay.Tensor("latent", dtype=forebay.DType.FLOAT16, shape=(4, 64, 64))).to_torch(
        "cuda:0")


@_workload("fields")
def _fields(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    plan = forebay.Plan(forebay.Dataset(str(data / "fields")), global_batch_size=8192, seed=0)
    return forebay.Pipeline(plan, forebay.Fields("uid", "label", "weight", "flag")).to_numpy()


@_workload("fields-lists")
def _fields_lists(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (a list field beside a scalar one, fields alone)
    plan = forebay.Plan(forebay.Dataset(str(data / "lists")), global_batch_size=8192, seed=0)
    return forebay.Pipeline(plan, forebay.Fields("uid", "hist")).to_numpy()


@_workload("tensor-lists")
def _tensor_lists(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (a list field placed by the tensor lane beside its tensor, on the GPU)
    plan = forebay.Plan(forebay.Dataset(str(data / "lists")), global_batch_size=4096, seed=0)
    return forebay.Pipeline(plan, forebay.Tensor("t", dtype=forebay.DType.FLOAT32, shape=(16,)),
                            forebay.Fields("uid", "hist")).to_torch("cuda:0")


def _lost_steps(forebay: Any) -> dict[str, Any]:
    """`to_torch`'s arguments that deliver a step whose every sample failed, in the forebay under test."""
    if hasattr(forebay, "OnFailure"):
        return {"on_failure": forebay.OnFailure.REPLACE_OR_ZERO}
    # (a baseline of 0.1.0rc4 or earlier)
    return {"failed_step": forebay.errors.FailedStep.DELIVER}


@_workload("audio-budget", "audio-replace")
def _audio(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (duration buckets and a padded budget of seconds per batch: the shared cost rule's planner; audio-replace: the
    # same plan over clips of which every 50th does not decode, each replaced, whole, in its batch, and a batch of
    # one failed clip delivered)
    ds = "audio" if name == "audio-budget" else "audio-replace"
    plan = forebay.Plan(forebay.Dataset(str(data / ds / "ds")), global_batch_size=64, seed=0,
                        units=forebay.Spans(max_seconds=8.0), batching=forebay.Budget(seconds=60, buckets=(2, 4, 6)),
                        last=forebay.Last.PARTIAL)
    pipe = forebay.Pipeline(plan, forebay.Audio(rate=16000))
    if name == "audio-replace":
        return pipe.to_torch("cuda:0", **_lost_steps(forebay))
    return pipe.to_torch("cuda:0")


@_workload("patches", "patches-replace")
def _patches(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (64^3 patches of 128^3 volumes, MONAI-style; patches-replace: the patches of every 8th volume fail, each
    # replaced, whole, in its batch)
    forebay._forebay.inject_failures(decode_rows=list(range(3, 32, 8)) if name == "patches-replace" else [])
    plan = forebay.Plan(forebay.Dataset(str(data / "volumes")), global_batch_size=8, seed=0,
                        units=forebay.Patches((64, 64, 64), per_row=4, at=forebay.Foreground("label", fraction=0.5)))
    return (forebay.Pipeline(plan, forebay.Tensor("image", role=forebay.Role.IMAGE),
                             forebay.Tensor("label", role=forebay.Role.MASK, belongs_to="image"))
            .to_torch("cuda:0", **_lost_steps(forebay)))


@_workload("image-tensor")
def _image_tensor(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (the join of two lanes over one plan: images beside a tensor column)
    plan = forebay.Plan(forebay.Dataset(str(data / "image-tensor" / "ds")), global_batch_size=128, seed=0)
    return (forebay.Pipeline(plan, forebay.Image(), forebay.Tensor("t", dtype=forebay.DType.FLOAT32, shape=(16,)))
            .transform(forebay.RandomResizedCrop(224), forebay.HFlip()).to_torch("cuda:0"))


@_workload("zarr")
def _zarr(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (overlapping windows of a Zarr v3 array, the decoded pool at 256 MiB)
    plan = forebay.Plan(forebay.Dataset(str(data / "zarr" / "index")), global_batch_size=32, seed=0,
                        units=forebay.Patches((24, 64, 64), at=forebay.Grid(stride=(12, 32, 32))))
    return forebay.Pipeline(plan, forebay.Tensor("t2m")).to_numpy(
        tuning=forebay.Tuning(pools=forebay.tuning.Pools(decoded_pool_mb=256)))


@_workload("vlm")
def _vlm(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (conversations with images: the images' patches and overviews beside the list fields, on the GPU)
    plan = forebay.Plan(forebay.Dataset(str(data / "vlm" / "ds")), global_batch_size=8, seed=0)
    images = forebay.ingest.Chat.IMAGES
    return forebay.Pipeline(
        plan, forebay.Image(images, name="patches", select=forebay.Patches()), forebay.Image(images, name="overview"),
        forebay.Fields(*forebay.ingest.Chat.COLUMNS),
    ).transform(forebay.Resize((512, 512), interpolation=forebay.Interpolation.LANCZOS),
                columns=["overview"]).to_torch("cuda:0")


@_workload("npy")
def _npy(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (ragged float32 arrays through the npy decoder, beside a scalar field, on the GPU)
    plan = forebay.Plan(forebay.Dataset(str(data / "npy-rows")), global_batch_size=256, seed=0)
    return forebay.Pipeline(plan, forebay.Tensor("emb"), forebay.Fields("label")).to_torch("cuda:0")


@_workload("pointcloud")
def _pointcloud(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (ragged points and intensities through the pointcloud decoder, beside a scalar field, on the GPU)
    plan = forebay.Plan(forebay.Dataset(str(data / "pointcloud")), global_batch_size=32, seed=0)
    dec = forebay.Decoder("pointcloud", options={"intensity": True})
    return forebay.Pipeline(plan, forebay.Tensor("cloud", decoder=dec), forebay.Fields("label")).to_torch("cuda:0")


@_workload("video")
def _video(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (clips of 16 consecutive frames at the stored size, decoded by NVDEC)
    plan = forebay.Plan(forebay.Dataset(str(data / "video" / "ds")), global_batch_size=8, seed=0,
                        units=forebay.Clips(frames=16))
    return forebay.Pipeline(plan, forebay.Video(decode=forebay.VideoDecode.NVDEC)).to_torch("cuda:0")


@_workload("image", "image-fields")
def _image(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (image-fields: the image lane with dataset fields projected from its selection)
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    plan = forebay.Plan(forebay.Dataset(str(data / "image")), global_batch_size=128, seed=0)
    sources: list[Any] = [forebay.Image()]
    if name == "image-fields":
        sources.append(forebay.Fields("class", "width", "height"))
    return (forebay.Pipeline(plan, *sources)
            .transform(forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize(mean, std))
            .to_torch("cuda:0"))


#: The image workloads' transform chain: sizing and flip in the decoder, then the augment stage's Normalize.
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


@_workload("image-window", "image-rule")
def _image_window(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (a window plan: blocks of adjacent rows read whole into a pool, each read serving up to 4 uses, decoded once
    # into a 256 MiB GPU pool; image-rule: the labelled table, every batch 8 classes of 16 images)
    window = forebay.StorageWindow(reuse=4, pool_mb=256, block_mb=16)
    if name == "image-window":
        plan = forebay.Plan(forebay.Dataset(str(data / "image")), global_batch_size=128, seed=0, shuffle=window)
    else:
        plan = forebay.Plan(forebay.Dataset(str(data / "image-labelled")), global_batch_size=128, seed=0,
                            shuffle=window, batching=forebay.PerBatch("label", k=16))
    return (forebay.Pipeline(plan, forebay.Image())
            .transform(forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize(MEAN, STD))
            .to_torch("cuda:0", tuning=forebay.Tuning(image=forebay.tuning.Image(gpu_pool_mb=256))))


@_workload("image-augment")
def _image_augment(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (every photometric kind of the augment stage after the decoder's crop and flip)
    plan = forebay.Plan(forebay.Dataset(str(data / "image")), global_batch_size=128, seed=0)
    return (forebay.Pipeline(plan, forebay.Image())
            .transform(forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.ColorJitter(0.4, 0.4, 0.4, 0.1),
                       forebay.GaussianBlur(23, sigma=(0.1, 2.0), p=0.5), forebay.Normalize(MEAN, STD),
                       forebay.RandomErasing(0.25))
            .to_torch("cuda:0"))


@_workload("image-geometric")
def _image_geometric(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (geometric ops only: the geometric stage moves the image and a points target, the tensor column read as
    # 8 points per image, with the same draws)
    plan = forebay.Plan(forebay.Dataset(str(data / "image-tensor" / "ds")), global_batch_size=128, seed=0)
    return (forebay.Pipeline(plan, forebay.Image(),
                             forebay.Tensor("t", dtype=forebay.DType.FLOAT32, shape=(8, 2), role=forebay.Role.POINTS,
                                            belongs_to="image"))
            .transform(forebay.Resize((256, 256)))
            .transform(forebay.RandomScale((1.0, 2**0.3), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8), forebay.RandomCrop((224, 224)), forebay.HFlip(0.5))
            .to_torch("cuda:0"))


@_workload("image-kernel")
def _image_kernel(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay
    import gate_kernels

    # (a user Triton kernel stage after a resize and centre crop)
    plan = forebay.Plan(forebay.Dataset(str(data / "image")), global_batch_size=128, seed=0)
    return (forebay.Pipeline(plan, forebay.Image()).transform(forebay.Resize(256), forebay.CenterCrop(224))
            .kernel(gate_kernels.jitter()).to_torch("cuda:0"))


@_workload("tensor-offsets")
def _tensor_offsets(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (tensor-raw's latents with 16 future rows of a float32 (7,) action per sample, within episodes of 128 rows)
    plan = forebay.Plan(forebay.Dataset(str(data / "tensor-offsets")), global_batch_size=256, seed=0)
    actions = forebay.Fields("offsets", rows=forebay.RowOffsets(tuple(range(16)), group="episode"))
    return forebay.Pipeline(plan, forebay.Tensor("latent", dtype=forebay.DType.FLOAT16, shape=(4, 64, 64)),
                            actions).to_torch("cuda:0")


@_workload("image-pack")
def _image_pack(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (the image folder as a local JPEG pack)
    plan = forebay.Plan(forebay.Pack(str(data / "pack")), global_batch_size=128, seed=0)
    return (forebay.Pipeline(plan, forebay.Image())
            .transform(forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize(MEAN, STD))
            .to_torch("cuda:0"))


@_workload("image-cpu")
def _image_cpu(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (image's chain on a CPU pipeline: CPU decode, crop and resize, and the CPU augment stage)
    plan = forebay.Plan(forebay.Dataset(str(data / "image")), global_batch_size=128, seed=0)
    return (forebay.Pipeline(plan, forebay.Image())
            .transform(forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize(MEAN, STD))
            .to_numpy())


@_workload("tensor-cpu")
def _tensor_cpu(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (tensor-fbzc on a CPU pipeline: the codec decoded on the CPU)
    plan = forebay.Plan(forebay.Dataset(str(data / "tensor-fbzc")), global_batch_size=256, seed=0)
    return forebay.Pipeline(plan, forebay.Tensor("latent", dtype=forebay.DType.FLOAT16, shape=(4, 64, 64))).to_numpy()


@_workload("audio-cpu")
def _audio_cpu(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (audio-budget on a CPU pipeline)
    plan = forebay.Plan(forebay.Dataset(str(data / "audio" / "ds")), global_batch_size=64, seed=0,
                        units=forebay.Spans(max_seconds=8.0), batching=forebay.Budget(seconds=60, buckets=(2, 4, 6)),
                        last=forebay.Last.PARTIAL)
    return forebay.Pipeline(plan, forebay.Audio(rate=16000)).to_numpy()


@_workload("patches-cpu")
def _patches_cpu(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (patches on a CPU pipeline)
    forebay._forebay.inject_failures(decode_rows=[])
    plan = forebay.Plan(forebay.Dataset(str(data / "volumes")), global_batch_size=8, seed=0,
                        units=forebay.Patches((64, 64, 64), per_row=4, at=forebay.Foreground("label", fraction=0.5)))
    return forebay.Pipeline(plan, forebay.Tensor("image", role=forebay.Role.IMAGE),
                            forebay.Tensor("label", role=forebay.Role.MASK, belongs_to="image")).to_numpy()


@_workload("video-cpu")
def _video_cpu(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (video's clips decoded by libavcodec on a CPU pipeline)
    plan = forebay.Plan(forebay.Dataset(str(data / "video" / "ds")), global_batch_size=8, seed=0,
                        units=forebay.Clips(frames=16))
    return forebay.Pipeline(plan, forebay.Video(decode=forebay.VideoDecode.CPU)).to_numpy()


@_workload("image-replace")
def _image_replace(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (image's chain over the table in which every 100th JPEG does not decode: each replaced, whole, in its batch)
    plan = forebay.Plan(forebay.Dataset(str(data / "image-replace" / "ds")), global_batch_size=128, seed=0)
    return (forebay.Pipeline(plan, forebay.Image())
            .transform(forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize(MEAN, STD))
            .to_torch("cuda:0", **_lost_steps(forebay)))


@_workload("tensor-replace")
def _tensor_replace(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (a tensor per file, every 100th file too short: each replaced, whole, in its batch)
    plan = forebay.Plan(forebay.Dataset(str(data / "tensor-replace" / "ds")), global_batch_size=256, seed=0)
    return (forebay.Pipeline(plan, forebay.Tensor("t", dtype=forebay.DType.FLOAT32, shape=(16,)))
            .to_torch("cuda:0", **_lost_steps(forebay)))


@_workload("video-replace")
def _video_replace(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (video with the decode of one clip in 100 failing (injected): each replaced, whole, in its batch)
    forebay._forebay.inject_failures(decode_rows=[37])
    plan = forebay.Plan(forebay.Dataset(str(data / "video" / "ds")), global_batch_size=8, seed=0,
                        units=forebay.Clips(frames=16))
    return (forebay.Pipeline(plan, forebay.Video(decode=forebay.VideoDecode.NVDEC))
            .to_torch("cuda:0", **_lost_steps(forebay)))


@_workload("npy-replace")
def _npy_replace(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    # (npy over rows of which every 100th blob is not whole rows: each replaced, whole, in its batch)
    plan = forebay.Plan(forebay.Dataset(str(data / "npy-rows-replace")), global_batch_size=256, seed=0)
    return (forebay.Pipeline(plan, forebay.Tensor("emb"), forebay.Fields("label"))
            .to_torch("cuda:0", **_lost_steps(forebay)))


def pipeline(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    return PIPELINES[name](name, data, tokens, tokens_small)


# ------------------------------------------------------------------------------------------- one run


class Sampler:
    """Peak device memory (NVML, this process) and resident pinned host memory, sampled in a thread."""

    def __init__(self, every: float = 0.5) -> None:
        self.device = 0
        self.pinned = 0
        self._stop = threading.Event()
        self._nvml: Any = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = (pynvml, pynvml.nvmlDeviceGetHandleByIndex(0))
        except Exception:  # noqa: BLE001, S110 (no NVML: no device figure)
            pass
        self._t = threading.Thread(target=self._run, args=(every,), daemon=True)
        self._t.start()

    def sample(self) -> None:
        pid = os.getpid()
        if self._nvml is not None:
            nv, h = self._nvml
            try:
                for p in nv.nvmlDeviceGetComputeRunningProcesses(h):
                    if p.pid == pid and p.usedGpuMemory:
                        self.device = max(self.device, int(p.usedGpuMemory))
            except Exception:  # noqa: BLE001, S110 (a process list NVML cannot read: no figure)
                pass
        pinned, nvidia = 0, False
        with open("/proc/self/smaps") as f:
            for line in f:
                if line[0] in "0123456789abcdef" and "-" in line.split(" ", 1)[0]:
                    nvidia = "/dev/nvidia" in line
                elif nvidia and line.startswith("Rss:"):
                    pinned += int(line.split()[1]) * 1024
        self.pinned = max(self.pinned, pinned)

    def _run(self, every: float) -> None:
        while not self._stop.wait(every):
            self.sample()

    def stop(self) -> None:
        self._stop.set()
        self._t.join()
        self.sample()


def _io_bytes(stats: dict[str, Any]) -> float:
    """Bytes the lanes' IO schedulers read (their summaries: "N reads (M parts, X MB)")."""
    total = 0.0
    for s in stats.get("io", []):
        try:
            total += float(s.split(" parts, ", 1)[1].split(" MB", 1)[0]) * 1e6
        except (IndexError, ValueError):
            pass
    return total


def _rchar() -> int:
    with open("/proc/self/io") as f:
        for line in f:
            if line.startswith("rchar:"):
                return int(line.split()[1])
    return 0


def _cpu() -> float:
    """CPU seconds of the process so far: every thread, user and system."""
    import resource

    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def _size(b: Any) -> int:
    """Samples in a batch: its `position` metadata."""
    return len(b["position"])


def one(name: str, data: Path, tokens: Path, tokens_small: Path, seconds: float, warmup: int = 10,
        harness: Path | None = None) -> dict[str, Any]:
    import warnings

    import forebay

    warnings.simplefilter("ignore", RuntimeWarning)
    torch: Any = None
    try:
        import torch
    except ImportError:
        pass
    sampler = Sampler()
    r0 = _rchar()
    t0 = time.perf_counter()
    pipe = _harness_pipeline(harness)(name, data, tokens, tokens_small)
    it = pipe.steps()
    _, b = next(it)
    first = time.perf_counter() - t0
    delivered = _size(b)
    del b
    for _ in range(warmup):
        _, b = next(it)
        delivered += _size(b)
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
    waits: list[float] = []
    samples = batches = failures = 0
    cpu0 = _cpu()
    start = time.perf_counter()
    while True:
        a = time.perf_counter()
        _, b = next(it)
        waits.append(time.perf_counter() - a)
        samples += _size(b)
        batches += 1
        failures += int(b.get("failures") or 0)
        del b
        if batches >= 10 and time.perf_counter() - start >= seconds:
            break
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
    wall = time.perf_counter() - start
    cpu = _cpu() - cpu0
    stats = pipe.stats()
    sampler.stop()
    it.close()
    delivered += samples
    waits.sort()
    q = lambda p: 1e3 * waits[min(len(waits) - 1, int(len(waits) * p))]
    io, rchar = _io_bytes(dict(stats)), _rchar() - r0
    return {"workload": name, "rate": samples / wall, "batches": batches, "first_s": first,
            "wait_p95_ms": q(0.95), "wait_p99_ms": q(0.99), "device_mb": sampler.device / 2**20,
            "pinned_mb": sampler.pinned / 2**20, "io_mb": io / 1e6, "rchar_mb": rchar / 1e6,
            "io_kb_per_sample": io / 1e3 / delivered, "rchar_kb_per_sample": rchar / 1e3 / delivered,
            "cpu_us": 1e6 * cpu / max(samples, 1), "failures": failures, "forebay": forebay.__file__}


# ------------------------------------------------------------------------------------------- identities


def build_info() -> dict[str, Any]:
    """The installed forebay of this interpreter: its version, where it was installed from, and a hash of its files.

    The hash covers every file of the installed package (the extension module and the Python files; not caches or
    hidden files), so two interpreters with the same hash run the same build."""
    import importlib.metadata

    import forebay

    pkg = Path(forebay.__file__).parent
    h = hashlib.sha256()
    for p in sorted(pkg.rglob("*")):
        if p.is_file() and not any(x == "__pycache__" or x.startswith(".") for x in p.relative_to(pkg).parts):
            h.update(p.relative_to(pkg).as_posix().encode() + b"\0")
            h.update(p.read_bytes())
    try:
        source = json.loads(importlib.metadata.distribution("forebay").read_text("direct_url.json") or "{}").get("url")
    except importlib.metadata.PackageNotFoundError:
        source = None
    return {"version": forebay.__version__, "package": str(pkg), "source": source, "build_id": h.hexdigest()[:16]}


def machine() -> dict[str, Any]:
    """What the measurements depend on outside the builds: GPU and driver, kernel, CPU and its governor, memory."""
    out: dict[str, Any] = {"kernel": platform.release()}
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                           capture_output=True, text=True, check=True, timeout=60)
        out["gpu"], out["driver"] = (s.strip() for s in r.stdout.splitlines()[0].split(","))
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        out["gpu"] = out["driver"] = None
    with open("/proc/cpuinfo") as f:
        out["cpu"] = next((ln.split(":", 1)[1].strip() for ln in f if ln.startswith("model name")), None)
    governors = set()
    for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_governor"):
        governors.add(p.read_text().strip())
    out["governor"] = ",".join(sorted(governors)) or None
    with open("/proc/meminfo") as f:
        kb = next(int(ln.split()[1]) for ln in f if ln.startswith("MemTotal:"))
    out["memory_gb"] = round(kb / 2**20)
    out["cpus"] = _cpu_list(gate_cpus())
    return out


def gate_cpus() -> list[int]:
    """The CPUs every measured run is confined to: those sharing CPU 0's last-level cache.

    A run whose threads spread over several last-level caches (the two core complexes of a Ryzen 5 3600) moves
    by up to 15% from run to run with where its threads land, on the host-bound workloads; confined to one cache
    it repeats within about 1%."""
    caches = sorted(Path("/sys/devices/system/cpu/cpu0/cache").glob("index[0-9]*"))
    levels = [(int((c / "level").read_text()), c) for c in caches if (c / "shared_cpu_list").exists()]
    if not levels:
        return sorted(os.sched_getaffinity(0))
    shared = max(levels, key=lambda x: x[0])[1] / "shared_cpu_list"
    cpus: list[int] = []
    for part in shared.read_text().strip().split(","):
        lo, _, hi = part.partition("-")
        cpus.extend(range(int(lo), int(hi or lo) + 1))
    return cpus


def _cpu_list(cpus: list[int]) -> str:
    """`cpus` as ranges: 0-2,6-8."""
    out: list[str] = []
    for c in sorted(cpus):
        if out and int(out[-1].rpartition("-")[2]) == c - 1:
            out[-1] = f"{out[-1].partition('-')[0]}-{c}"
        else:
            out.append(str(c))
    return ",".join(out)


def measurement_hash() -> str:
    """A hash of the code that measures a run: a change to it makes earlier runs incomparable."""
    parts = [str(HARNESS)] + [inspect.getsource(f) for f in (one, Sampler, _io_bytes, _rchar, _cpu, _size)]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def workload_hash(name: str) -> str:
    """A hash of a workload's pipeline function."""
    return hashlib.sha256(inspect.getsource(PIPELINES[name]).encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------- spawning


def _sides(a: argparse.Namespace) -> dict[str, tuple[str, Path | None, list[str]]]:
    """`run`'s and `trace`'s two builds: each one's interpreter, the `paired.py` whose workloads it runs (None: this
    file's) and its dataset arguments (the baseline's `--baseline-*` ones where given, else the candidate's)."""
    def args(data: Path, tokens: Path, small: Path) -> list[str]:
        return ["--data", str(data), "--tokens", str(tokens), "--tokens-small", str(small), "--seconds", str(a.seconds)]
    return {"baseline": (a.baseline, a.baseline_harness,
                         args(a.baseline_data or a.data, a.baseline_tokens or a.tokens,
                              a.baseline_tokens_small or a.tokens_small)),
            "candidate": (a.candidate, None, args(a.data, a.tokens, a.tokens_small))}


def _spawn(python: str, name: str, a: argparse.Namespace, harness: Path | None = None,
           paths: list[str] | None = None) -> dict[str, Any]:
    cmd = [python, str(HERE), "one", name, *(paths or ["--data", str(a.data), "--tokens", str(a.tokens),
           "--tokens-small", str(a.tokens_small), "--seconds", str(a.seconds)])]
    if harness is not None:
        cmd += ["--harness", str(harness)]
    cpus = gate_cpus()
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(Path.home()), timeout=600, check=False,
                       preexec_fn=lambda: os.sched_setaffinity(0, cpus))
    if r.returncode != 0:
        raise RuntimeError(f"{python} {name}: {r.stderr[-3000:]}")
    out: dict[str, Any] = json.loads(r.stdout.strip().splitlines()[-1])
    return out


def _build_of(python: str) -> dict[str, Any]:
    r = subprocess.run([python, str(HERE), "build"], capture_output=True, text=True, cwd=str(Path.home()),
                       timeout=600, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"{python} build: {r.stderr[-3000:]}")
    out: dict[str, Any] = json.loads(r.stdout.strip().splitlines()[-1])
    return out


def _read_runs(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


# ------------------------------------------------------------------------------------------- pairs


def run(a: argparse.Namespace) -> None:
    a.out.mkdir(parents=True, exist_ok=True)
    log = (a.out / "runs.jsonl").open("a")
    builds = _sides(a)
    for name in a.workloads:
        for python, harness, paths in builds.values():  # (warm the page cache; discarded)
            _spawn(python, name, a, harness, paths)
        for i in range(a.pairs):
            order = ("baseline", "candidate") if i % 2 == 0 else ("candidate", "baseline")
            for side in order:
                python, harness, paths = builds[side]
                r = _spawn(python, name, a, harness, paths)
                r.update(side=side, pair=i, order=order.index(side), load=os.getloadavg()[0], time=time.time())
                log.write(json.dumps(r) + "\n")
                log.flush()
                print(f"{name} pair {i} {side}: {r['rate']:,.0f}/s", flush=True)
    log.close()
    report(a.out)


def _t95(n: int) -> float:
    """Student's t two-sided 95% quantile for n - 1 degrees of freedom."""
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
             11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 19: 2.093, 24: 2.064, 29: 2.045}
    df = n - 1
    return table.get(df) or table[max(k for k in table if k <= df)]


def ratio_ci(logs: list[float], boot: int = 10000) -> dict[str, float]:
    """The geometric-mean ratio and 95% intervals (t and bootstrap) of paired log-ratios."""
    n = len(logs)
    m = statistics.fmean(logs)
    sd = statistics.stdev(logs) if n > 1 else 0.0
    h = _t95(n) * sd / math.sqrt(n) if n > 1 else float("inf")
    rng = random.Random(0)
    means = sorted(statistics.fmean(rng.choices(logs, k=n)) for _ in range(boot))
    return {"ratio": math.exp(m), "t_low": math.exp(m - h), "t_high": math.exp(m + h),
            "boot_low": math.exp(means[int(0.025 * boot)]), "boot_high": math.exp(means[int(0.975 * boot) - 1]),
            "n": n}


def report(out: Path, more: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Print and save (`OUT/report.json`) the paired comparison of the runs in `out` and in the `more` directories."""
    by: dict[str, dict[tuple[int, int], dict[str, dict[str, Any]]]] = {}
    for i, d in enumerate((out, *more)):
        for x in (d / "runs.jsonl").read_text().splitlines():
            if x.strip():
                r = json.loads(x)
                by.setdefault(r["workload"], {}).setdefault((i, r["pair"]), {})[r["side"]] = r
    result: dict[str, Any] = {}
    print(f"{'workload':14} {'pairs':>5} {'ratio':>7} {'t 95% CI':>17} {'boot 95% CI':>17} {'gate':>5}   "
          "baseline / candidate medians: rate, first s, p95 / p99 wait ms, device MB, pinned MB, io MB, CPU us/sample")
    keys = ("rate", "first_s", "wait_p95_ms", "wait_p99_ms", "device_mb", "pinned_mb", "io_mb", "cpu_us")
    for name, runs in by.items():
        pairs = [p for p in runs.values() if len(p) == 2]
        if not pairs:
            continue
        ci = ratio_ci([math.log(p["candidate"]["rate"] / p["baseline"]["rate"]) for p in pairs])
        ok = ci["ratio"] >= GATE
        tight = min(ci["t_low"], ci["boot_low"]) >= GATE
        sides: dict[str, dict[str, float]] = {}
        for side in ("baseline", "candidate"):
            sides[side] = {k: statistics.median(p[side][k] for p in pairs if k in p[side]) for k in keys
                           if any(k in p[side] for p in pairs)}
        result[name] = {**ci, "pass": ok, "tight": tight, **{f"{s}_{k}": v for s, d in sides.items() for k, v in d.items()}}

        def fmt(d: dict[str, float]) -> str:
            return (f"{d['rate']:,.0f}/s {d['first_s']:.2f} {d['wait_p95_ms']:.2f}/{d['wait_p99_ms']:.2f} "
                    f"{d['device_mb']:.0f} {d['pinned_mb']:.0f} {d['io_mb']:.0f}"
                    + (f" {d['cpu_us']:.2f}" if "cpu_us" in d else ""))

        print(f"{name:14} {ci['n']:5d} {ci['ratio']:7.4f} [{ci['t_low']:.4f}, {ci['t_high']:.4f}] "
              f"[{ci['boot_low']:.4f}, {ci['boot_high']:.4f}] {('pass' if tight else 'pass?') if ok else 'FAIL':>5}   "
              f"{fmt(sides['baseline'])}  |  {fmt(sides['candidate'])}")
    (out / "report.json").write_text(json.dumps(result, indent=1))
    return result


# ------------------------------------------------------------------------------------------- where the time went

#: perf stat's counters around the delivery loop (`trace --perf-stat`).
PERF_EVENTS = ("instructions", "cycles", "branches", "branch-misses")


def _harness_pipeline(harness: Path | None) -> Callable[[str, Path, Path, Path], Any]:
    """The workloads' `pipeline` function: this file's, or that of another copy of `paired.py` (`harness`), for a
    build whose API this file's workloads do not use."""
    if harness is None:
        return pipeline
    import importlib.util

    spec = importlib.util.spec_from_file_location("gate_harness", harness)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gate_harness"] = mod
    spec.loader.exec_module(mod)
    out: Callable[[str, Path, Path, Path], Any] = mod.pipeline
    return out


def trace_one(name: str, paths: dict[str, Any], seconds: float, out: Path, harness: Path | None = None,
              max_events: int = 2_000_000, control: tuple[str, str] | None = None, warmup: int = 10) -> dict[str, Any]:
    """One run of `name` as `one` times it: warm-up batches, then `seconds` of delivery, recorded by `forebay.trace`
    into `out` (with `control`, perf stat's control and acknowledgement FIFOs, the loop runs untraced between
    perf stat's `enable` and `disable` instead). Returns the samples and the delivery time of every timed batch
    (`time.monotonic_ns`: the trace's clock)."""
    import contextlib
    import warnings

    import forebay

    warnings.simplefilter("ignore", RuntimeWarning)
    torch: Any = None
    try:
        import torch
    except ImportError:
        pass
    sync = torch is not None and torch.cuda.is_available()
    pipe = _harness_pipeline(harness)(name, Path(paths["data"]), Path(paths["tokens"]), Path(paths["tokens_small"]))
    it = pipe.steps()
    for _ in range(warmup + 1):
        _, b = next(it)
        del b
    if sync:
        torch.cuda.synchronize()
    ctl = ack = None
    if control is not None:
        ctl, ack = open(control[0], "w"), open(control[1])  # noqa: SIM115 (held over the loop)
    region = contextlib.nullcontext() if control is not None else forebay.trace(out, max_events=max_events)
    delivered: list[tuple[int, int]] = []
    with warnings.catch_warnings(record=True) as caught, region:
        warnings.simplefilter("always", UserWarning)  # (the recorder's warning of spans over its cap)
        if ctl is not None and ack is not None:
            ctl.write("enable\n")
            ctl.flush()
            ack.readline()
        t0 = time.monotonic_ns()
        start = time.perf_counter()
        while True:
            _, b = next(it)
            delivered.append((time.monotonic_ns(), _size(b)))
            del b
            if len(delivered) >= 10 and time.perf_counter() - start >= seconds:
                break
        if sync:
            torch.cuda.synchronize()
        if ctl is not None and ack is not None:
            ctl.write("disable\n")
            ctl.flush()
            ack.readline()
    it.close()
    # ("forebay.trace: N spans over max_events=M were dropped")
    over = [str(w.message).split()[1] for w in caught if "spans over max_events" in str(w.message)]
    return {"workload": name, "start_ns": t0, "delivered": delivered, "dropped": int(over[0]) if over else 0,
            "forebay": forebay.__file__}


def thread_kind(name: str) -> str:
    """A thread's kind, from its name: the name without a trailing number (`forebay-decode-3` -> `forebay-decode`);
    threads Rust did not name (the consumer's and Python's own threads) are `python`."""
    kind = name.rstrip("0123456789").rstrip("-_ #") or name
    return "python" if kind == "thread" else kind


def aggregate(trace: dict[str, Any], start_ns: int, delivered: Sequence[tuple[int, int]],
              dropped: int = 0) -> dict[str, Any]:
    """Per span name and thread kind, the spans' count and total time (ns) over the delivered samples.

    `trace` is `forebay.trace`'s Chrome trace JSON, `delivered` the `(time_ns, samples)` of each batch delivered after
    `start_ns`. When the recorder dropped spans over its cap (`dropped` of them; it keeps the first ones), only the
    batches delivered by the end of the last recorded span count, so the times stay per sample of one window."""
    kinds = {e["tid"]: thread_kind(e["args"]["name"]) for e in trace["traceEvents"] if e.get("ph") == "M"
             and e.get("name") == "thread_name"}
    spans = [e for e in trace["traceEvents"] if e.get("ph") == "X"]
    end = max((t for t, _ in delivered), default=start_ns)
    truncated = dropped > 0
    if truncated and spans:
        end = min(end, max(int(1e3 * (e["ts"] + e["dur"])) for e in spans))
    samples = sum(n for t, n in delivered if t <= end)
    batches = sum(1 for t, _ in delivered if t <= end)
    out: dict[str, dict[str, dict[str, float]]] = {}
    for e in spans:
        d = out.setdefault(e["name"], {}).setdefault(kinds.get(e["tid"], "?"), {"count": 0, "total_ns": 0.0})
        d["count"] += 1
        d["total_ns"] += 1e3 * e["dur"]
    return {"samples": samples, "batches": batches, "seconds": (end - start_ns) / 1e9, "truncated": truncated,
            "spans": out}


def _perf_counts(path: Path) -> dict[str, float]:
    """perf stat's CSV (`-x,`): {event: count}; `user_only` is 1 when perf counted user space alone (`:u` events:
    `kernel.perf_event_paranoid` 2 or more for an unprivileged user)."""
    out: dict[str, float] = {}
    user = []
    for line in path.read_text().splitlines():
        f = line.split(",")
        if len(f) > 2 and f[0].replace(".", "", 1).isdigit():
            ev, _, mod = f[2].partition(":")
            out[ev] = float(f[0])
            user.append(mod == "u")
    out["user_only"] = float(bool(user) and all(user))
    return out


def _spawn_trace(python: str, name: str, a: argparse.Namespace, side_dir: Path, harness: Path | None,
                 paths: list[str], perf: bool) -> dict[str, Any]:
    """Run `trace-one` in a fresh process of `python` (under perf stat with `perf`) and aggregate its trace."""
    side_dir.mkdir(parents=True, exist_ok=True)
    trace_path, info = side_dir / f"{name}.trace.json", side_dir / f"{name}.run.json"
    cmd = [python, str(HERE), "trace-one", name, *paths, "--trace", str(trace_path),
           "--info", str(info), "--max-events", str(a.max_events)]
    if harness is not None:
        cmd += ["--harness", str(harness)]
    counts = side_dir / f"{name}.perf.csv"
    if perf:
        ctl, ack = side_dir / f"{name}.perf.ctl", side_dir / f"{name}.perf.ack"
        for f in (ctl, ack):
            f.unlink(missing_ok=True)
            os.mkfifo(f)
        cmd = ["perf", "stat", "-x,", "-o", str(counts), "-e", ",".join(PERF_EVENTS), "--delay=-1",
               "--control", f"fifo:{ctl},{ack}", "--", *cmd, "--perf-control", f"{ctl},{ack}"]
    cpus = gate_cpus()
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(Path.home()), timeout=900, check=False,
                       preexec_fn=lambda: os.sched_setaffinity(0, cpus))
    if r.returncode != 0:
        raise RuntimeError(f"{python} {name}: {r.stderr[-3000:]}")
    run = json.loads(info.read_text())
    if perf:
        samples = sum(n for _, n in run["delivered"])
        got = _perf_counts(counts)
        user = got.pop("user_only")
        return {"perf": {**{k: v / max(samples, 1) for k, v in got.items()}, "user_only": bool(user)},
                "samples": samples}
    agg = aggregate(json.loads(trace_path.read_text()), run["start_ns"], run["delivered"], run["dropped"])
    agg["dropped"] = run["dropped"]
    return agg


def _per_sample(side: dict[str, Any]) -> dict[tuple[str, str], tuple[float, float]]:
    """{(span, thread kind): (us per delivered sample, spans per delivered batch)} of one build's aggregate."""
    n, steps = max(side["samples"], 1), max(side["batches"], 1)
    return {(name, kind): (d["total_ns"] / 1e3 / n, d["count"] / steps) for name, kinds in side["spans"].items()
            for kind, d in kinds.items()}


def trace_table(result: dict[str, Any]) -> str:
    """The side-by-side table of `trace`'s result: per workload, every (span, thread kind) of both builds sorted by
    the change in time per delivered sample (the largest increase first), then the spans of one build only."""
    lines: list[str] = []
    for name, w in result.items():
        b, c = w["baseline"], w["candidate"]
        lines.append(f"== {name}: baseline {b['samples'] / max(b['seconds'], 1e-9):,.0f}/s traced, candidate "
                     f"{c['samples'] / max(c['seconds'], 1e-9):,.0f}/s traced (us per delivered sample, spans per "
                     "batch)")
        for side in ("baseline", "candidate"):
            if w[side].get("truncated"):
                lines.append(f"   {side}: {w[side]['dropped']} spans over --max-events dropped; the figures cover "
                             f"the first {w[side]['seconds']:.1f} s")
        pb, pc = _per_sample(b), _per_sample(c)
        both = sorted(set(pb) & set(pc), key=lambda k: pc[k][0] - pb[k][0], reverse=True)
        lines.append(f"   {'span':28} {'thread':18} {'base us':>10} {'cand us':>10} {'delta us':>10} {'ratio':>7} "
                     f"{'base n':>9} {'cand n':>9}")
        for k in both:
            (tb, nb), (tc, nc) = pb[k], pc[k]
            ratio = f"{tc / tb:7.3f}" if tb > 0 else f"{'-':>7}"
            lines.append(f"   {k[0]:28} {k[1]:18} {tb:10.3f} {tc:10.3f} {tc - tb:+10.3f} {ratio} {nb:9.2f} {nc:9.2f}")
        for side, own, other in (("baseline", pb, pc), ("candidate", pc, pb)):
            only = sorted(set(own) - set(other), key=lambda k: own[k][0], reverse=True)
            for k in only:
                lines.append(f"   {k[0]:28} {k[1]:18} only in the {side}: {own[k][0]:.3f} us per sample, "
                             f"{own[k][1]:.2f} spans per batch")
        if "perf" in b and "perf" in c:
            where = " (user space)" if b["perf"].get("user_only") else ""
            lines.append(f"   perf stat per delivered sample{where}:")
            for ev in PERF_EVENTS:
                if ev in b["perf"] and ev in c["perf"]:
                    x, y = b["perf"][ev], c["perf"][ev]
                    lines.append(f"   {ev:28} {x:14,.0f} {y:14,.0f} {y / x if x else float('nan'):7.3f}")
        elif "perf_note" in w:
            lines.append(f"   perf stat: {w['perf_note']}")
    return "\n".join(lines)


def trace(a: argparse.Namespace) -> dict[str, Any]:
    """Per workload, one traced run of each build (a fresh process each, `run`'s warm-up and seconds), aggregated per
    span and thread kind; printed side by side and saved (`OUT/trace.json`, `OUT/trace.txt`, each run's trace under
    `OUT/<side>/`)."""
    import shutil

    a.out.mkdir(parents=True, exist_ok=True)
    builds = _sides(a)
    perf_note = None
    if a.perf_stat and shutil.which("perf") is None:
        perf_note = "skipped: perf is not installed"
    result: dict[str, Any] = {}
    for name in a.workloads:
        w: dict[str, Any] = {}
        for side, (python, harness, paths) in builds.items():
            w[side] = _spawn_trace(python, name, a, a.out / side, harness, paths, perf=False)
            print(f"{name} {side}: {w[side]['samples']:,} samples traced", flush=True)
        if a.perf_stat and perf_note is None:
            try:
                for side, (python, harness, paths) in builds.items():
                    w[side]["perf"] = _spawn_trace(python, name, a, a.out / side, harness, paths, perf=True)["perf"]
            except RuntimeError as e:
                perf_note = f"skipped: perf stat failed ({str(e).strip().splitlines()[-1][:200]})"
        if perf_note is not None and a.perf_stat:
            w["perf_note"] = perf_note
        result[name] = w
    (a.out / "trace.json").write_text(json.dumps(result, indent=1))
    table = trace_table(result)
    (a.out / "trace.txt").write_text(table + "\n")
    print(table)
    return result


# ------------------------------------------------------------------------------------------- stored reference

#: The measures besides throughput that a reference summarises and `check` compares (higher is worse for each),
#: with the smallest absolute change worth marking: below it a relative change is noise of the measurement.
MEASURES: dict[str, float] = {"first_s": 0.02, "wait_p95_ms": 0.05, "wait_p99_ms": 0.05, "cpu_us": 0.01,
                              "device_mb": 8.0, "pinned_mb": 8.0, "io_kb_per_sample": 0.01,
                              "rchar_kb_per_sample": 0.01}


def _boot_ci(stat: Callable[..., float], samples: Sequence[Sequence[float]], boot: int = 10000) -> tuple[float, float]:
    """A 95% percentile bootstrap interval of `stat` over the samples, each resampled with replacement."""
    rng = random.Random(0)
    got = sorted(stat(*(rng.choices(s, k=len(s)) for s in samples)) for _ in range(boot))
    return got[int(0.025 * boot)], got[int(0.975 * boot) - 1]


def _summary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    rates = [r["rate"] for r in runs]
    low, high = _boot_ci(statistics.median, [rates])
    out: dict[str, Any] = {"runs": len(runs), "rate": statistics.median(rates), "rate_low": low, "rate_high": high,
                           "cv": statistics.stdev(rates) / statistics.fmean(rates) if len(rates) > 1 else 0.0}
    for k in MEASURES:
        vals = [r[k] for r in runs if k in r]
        if vals:
            out[k] = statistics.median(vals)
    return out


def _paths(a: argparse.Namespace) -> dict[str, Any]:
    return {"data": str(a.data), "tokens": str(a.tokens), "tokens_small": str(a.tokens_small), "seconds": a.seconds}


def reference(a: argparse.Namespace) -> int:
    """Measure one build into `a.out`: `runs.jsonl` and `summary.json`. Returns the exit status."""
    a.out.mkdir(parents=True, exist_ok=True)
    python = os.path.abspath(a.python)
    fp = {"machine": machine(), "build": _build_of(python), "measurement": measurement_hash(), **_paths(a)}
    path = a.out / "summary.json"
    old: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
    if old:
        keys = ("machine", "measurement", "data", "tokens", "tokens_small", "seconds")
        differs = [k for k in keys if old[k] != fp[k]]
        if old["build"]["build_id"] != fp["build"]["build_id"]:
            differs.append("build")
        if differs:
            print(f"{a.out} holds a reference of another {', '.join(differs)}: use a new directory", file=sys.stderr)
            return 3
    runs_path = a.out / "runs.jsonl"
    runs = _read_runs(runs_path)
    for name in a.workloads:
        h = workload_hash(name)
        if any(r["workload"] == name and r["workload_hash"] != h for r in runs):
            print(f"{a.out} holds runs of another definition of {name}: use a new directory", file=sys.stderr)
            return 3
        have = sum(r["workload"] == name for r in runs)
        if have >= a.runs:
            continue
        _spawn(python, name, a)  # (warm the page cache; discarded)
        with runs_path.open("a") as log:
            for i in range(have, a.runs):
                r = _spawn(python, name, a)
                r.update(run=i, workload_hash=h, load=os.getloadavg()[0], time=time.time())
                runs.append(r)
                log.write(json.dumps(r) + "\n")
                log.flush()
                print(f"{name} run {i}: {r['rate']:,.0f}/s", flush=True)
    by: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by.setdefault(r["workload"], []).append(r)
    summary = {**fp, "python": python, "label": a.label or old.get("label"), "harness": HARNESS,
               "workloads": {n: {**_summary(rs), "workload_hash": rs[0]["workload_hash"]} for n, rs in by.items()}}
    path.write_text(json.dumps(summary, indent=1))
    print(f"{'workload':16} {'runs':>4} {'median':>12} {'95% CI of the median':>24} {'CV':>6}")
    for n, s in summary["workloads"].items():
        print(f"{n:16} {s['runs']:4d} {s['rate']:12,.0f} [{s['rate_low']:10,.0f}, {s['rate_high']:10,.0f}] "
              f"{100 * s['cv']:5.1f}%")
    return 0


def _schedule(runs: int, drift: int) -> list[str]:
    """The order of a check's runs: the candidate's, with the baseline's spread evenly among them."""
    n = runs + drift
    at = {int((k + 0.5) * n / drift) for k in range(drift)} if drift else set()
    order, c = [], 0
    for i in range(n):
        if i in at or c == runs:
            order.append("baseline")
        else:
            order.append("candidate")
            c += 1
    return order


def check(a: argparse.Namespace) -> int:
    """Compare a candidate with a stored reference; returns the exit status (0 pass, 2 pass?, 1 FAIL, 3 DRIFT)."""
    ref = json.loads((a.reference / "summary.json").read_text())
    stored = _read_runs(a.reference / "runs.jsonl")
    baseline = os.path.abspath(a.baseline) if a.baseline else ref["python"]
    candidate = os.path.abspath(a.candidate)
    now = {"machine": machine(), "build": _build_of(baseline)["build_id"], "measurement": measurement_hash()}
    was = {"machine": ref["machine"], "build": ref["build"]["build_id"], "measurement": ref["measurement"]}
    changed = [f"{k}: {was[k]} -> {v}" for k, v in now.items() if was[k] != v]
    if changed:
        print("DRIFT: the reference was measured elsewhere; re-sweep the reference or use a matching setup:")
        for c in changed:
            print("   ", c)
        return 3
    cbuild = _build_of(candidate)
    ns = argparse.Namespace(data=Path(ref["data"]), tokens=Path(ref["tokens"]), tokens_small=Path(ref["tokens_small"]),
                            seconds=ref["seconds"])
    names = a.workloads or list(ref["workloads"])
    missing = [n for n in names if n not in ref["workloads"]]
    if missing:
        print(f"the reference has no runs of {', '.join(missing)}: add them with `reference --workloads`",
              file=sys.stderr)
        return 3
    log = None
    if a.out is not None:
        a.out.mkdir(parents=True, exist_ok=True)
        log = (a.out / "runs.jsonl").open("a")
    print(f"candidate {candidate} (build {cbuild['build_id']}) against the reference {ref.get('label') or ''} "
          f"(build {ref['build']['build_id']}), {a.runs} candidate and {a.drift_runs} baseline runs per workload")
    results: dict[str, dict[str, Any]] = {}
    for name in names:
        s = ref["workloads"][name]
        if s["workload_hash"] != workload_hash(name):
            results[name] = {"verdict": "DRIFT", "why": "the workload's definition changed since the reference"}
            print(f"{name:16} DRIFT: the workload's definition changed since the reference")
            continue
        _spawn(candidate, name, ns)  # (warm the page cache; discarded)
        got: dict[str, list[dict[str, Any]]] = {"candidate": [], "baseline": []}
        for side in _schedule(a.runs, a.drift_runs):
            r = _spawn(candidate if side == "candidate" else baseline, name, ns)
            r.update(side=side, load=os.getloadavg()[0], time=time.time())
            got[side].append(r)
            if log is not None:
                log.write(json.dumps(r) + "\n")
                log.flush()
        results[name] = _verdict(name, s, [r["rate"] for r in stored if r["workload"] == name], got)
    if log is not None:
        log.close()
    verdicts = [r["verdict"] for r in results.values()]
    escalate = [n for n, r in results.items() if r["verdict"] in ("FAIL", "pass?")]
    if escalate and "DRIFT" not in verdicts:
        out = a.out / "paired" if a.out is not None else a.reference.parent / f"paired-{time.strftime('%Y%m%d-%H%M')}"
        cmd = [sys.executable, str(HERE), "run", "--baseline", baseline, "--candidate", candidate,
               "--data", ref["data"], "--tokens", ref["tokens"], "--tokens-small", ref["tokens_small"],
               "--seconds", str(ref["seconds"]), "--pairs", "20", "--out", str(out), "--workloads", *escalate]
        print("escalate to a paired run:\n   ", shlex.join(cmd))
    if a.out is not None:
        (a.out / "check.json").write_text(json.dumps({"reference": str(a.reference), "candidate": candidate,
                                                      "candidate_build": cbuild, "workloads": results}, indent=1))
    if "DRIFT" in verdicts:
        print("DRIFT: the baseline moved since the reference; re-sweep the reference on a quiet machine")
        return 3
    return 1 if "FAIL" in verdicts else 2 if "pass?" in verdicts else 0


def drift_tolerance(cv: float, n_ref: int, n_drift: int) -> float:
    """How far the fresh baseline median may move from the stored median before `check` refuses a verdict.

    The larger of `DRIFT` and the noise of the difference of two medians: `DRIFT_Z * sqrt(pi / 2) * cv *
    sqrt(1 / n_drift + 1 / n_ref)`, where `cv` is the stored runs' coefficient of variation and `sqrt(pi / 2)` the
    standard error of a median over that of a mean (normal runs)."""
    if n_drift < 1 or n_ref < 1:
        return DRIFT
    return max(DRIFT, DRIFT_Z * math.sqrt(math.pi / 2) * cv * math.sqrt(1 / n_drift + 1 / n_ref))


def _verdict(name: str, s: dict[str, Any], stored: list[float], got: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Print and return one workload's verdict: drift, ratio and its interval, and the other measures."""
    cand = [r["rate"] for r in got["candidate"]]
    drift = statistics.median(r["rate"] for r in got["baseline"]) / s["rate"] if got["baseline"] else 1.0
    ratio = statistics.median(cand) / s["rate"]
    low, high = _boot_ci(lambda c, b: statistics.median(c) / statistics.median(b), [cand, stored])
    tol = drift_tolerance(s["cv"], s["runs"], len(got["baseline"]))
    if abs(drift - 1) > tol:
        verdict = "DRIFT"
    elif ratio >= GATE:
        verdict = "pass" if low >= GATE else "pass?"
    else:
        verdict = "FAIL"
    measures, worse = {}, []
    for k, floor in MEASURES.items():
        vals = [r[k] for r in got["candidate"] if k in r]
        if k not in s or not vals:
            continue
        c = statistics.median(vals)
        measures[k] = (s[k], c)
        if c > s[k] * (1 + WORSE) and c - s[k] > floor:
            worse.append(k)
    print(f"{name:16} drift {drift:6.4f} (±{tol:.3f})  ratio {ratio:6.4f} [{low:.4f}, {high:.4f}]  {verdict:5}  "
          f"{s['rate']:,.0f}/s -> {statistics.median(cand):,.0f}/s")
    print(" " * 17 + "  ".join(f"{k} {v[0]:.3g}->{v[1]:.3g}{' WORSE' if k in worse else ''}"
                               for k, v in measures.items()))
    return {"verdict": verdict, "drift": drift, "drift_tolerance": tol, "ratio": ratio, "low": low, "high": high, "candidate_rates": cand,
            "baseline_rates": [r["rate"] for r in got["baseline"]], "measures": measures, "worse": worse}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    every = WORKLOADS + NEW

    def paths(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data", type=Path, default=SCRATCH / "rev3" / "gate-data")
        p.add_argument("--tokens", type=Path, default=SCRATCH / "tokbench" / "full")
        p.add_argument("--tokens-small", type=Path, default=SCRATCH / "tokbench" / "small")
        p.add_argument("--images", type=Path, default=SCRATCH / "datasets" / "imagenette" / "imagenette500")
        p.add_argument("--seconds", type=float, default=20.0)

    def sides(p: argparse.ArgumentParser) -> None:
        p.add_argument("--baseline-harness", type=Path,
                       help="a paired.py whose workloads the baseline build runs (one of its own API)")
        p.add_argument("--baseline-data", type=Path, help="the baseline's --data (default: the candidate's)")
        p.add_argument("--baseline-tokens", type=Path, help="the baseline's --tokens (default: the candidate's)")
        p.add_argument("--baseline-tokens-small", type=Path,
                       help="the baseline's --tokens-small (default: the candidate's)")

    paths(sub.add_parser("data"))
    o = sub.add_parser("one")
    o.add_argument("workload")
    paths(o)
    o.add_argument("--harness", type=Path, help="a paired.py whose workload this build runs (one of its own API)")
    sub.add_parser("build")
    r = sub.add_parser("run")
    paths(r)
    r.add_argument("--baseline", required=True)
    r.add_argument("--candidate", required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--pairs", type=int, default=10)
    r.add_argument("--workloads", nargs="+", default=WORKLOADS, choices=every)
    sides(r)
    tr = sub.add_parser("trace")
    paths(tr)
    tr.add_argument("--baseline", required=True)
    tr.add_argument("--candidate", required=True)
    tr.add_argument("--out", type=Path, required=True)
    tr.add_argument("--workloads", nargs="+", default=WORKLOADS, choices=every)
    sides(tr)
    tr.add_argument("--max-events", type=int, default=2_000_000)
    tr.add_argument("--perf-stat", action="store_true",
                    help="also count instructions, cycles, branches and misses of the delivery loop (perf stat)")
    to = sub.add_parser("trace-one")
    to.add_argument("workload")
    paths(to)
    to.add_argument("--trace", type=Path, required=True)
    to.add_argument("--info", type=Path, required=True)
    to.add_argument("--harness", type=Path)
    to.add_argument("--max-events", type=int, default=2_000_000)
    to.add_argument("--perf-control", help="perf stat's control and acknowledgement FIFOs, CTL,ACK")
    rp = sub.add_parser("report")
    rp.add_argument("out", type=Path)
    rp.add_argument("more", type=Path, nargs="*", help="more run directories of the same builds, pooled")
    rf = sub.add_parser("reference")
    paths(rf)
    rf.add_argument("--python", required=True, help="the interpreter of the build to measure")
    rf.add_argument("--out", type=Path, required=True)
    rf.add_argument("--runs", type=int, default=15)
    rf.add_argument("--label", help="a name for the build, such as its git revision")
    rf.add_argument("--workloads", nargs="+", default=WORKLOADS, choices=every)
    c = sub.add_parser("check")
    c.add_argument("--reference", type=Path, required=True)
    c.add_argument("--candidate", required=True)
    c.add_argument("--baseline", help="the interpreter of the reference's build (default: the one it recorded)")
    c.add_argument("--runs", type=int, default=5)
    c.add_argument("--drift-runs", type=int, default=2)
    c.add_argument("--out", type=Path, help="where to keep the runs (runs.jsonl) and verdicts (check.json)")
    c.add_argument("--workloads", nargs="+", choices=every, help="default: every workload of the reference")
    a = ap.parse_args()
    if a.cmd == "data":
        make_data(a.data, a.images)
    elif a.cmd == "one":
        print(json.dumps(one(a.workload, a.data, a.tokens, a.tokens_small, a.seconds, harness=a.harness)))
    elif a.cmd == "build":
        print(json.dumps(build_info()))
    elif a.cmd == "run":
        run(a)
    elif a.cmd == "trace":
        trace(a)
    elif a.cmd == "trace-one":
        ctl, _, ack = (a.perf_control or "").partition(",")
        got = trace_one(a.workload, _paths(a), a.seconds, a.trace, a.harness, a.max_events,
                        (ctl, ack) if a.perf_control else None)
        a.info.write_text(json.dumps(got))
    elif a.cmd == "reference":
        return reference(a)
    elif a.cmd == "check":
        return check(a)
    else:
        report(a.out, tuple(a.more))
    return 0


if __name__ == "__main__":
    sys.exit(main())
