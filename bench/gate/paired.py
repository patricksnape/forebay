"""Paired benchmark gate: a candidate build against a baseline build, in alternating order.

    python bench/gate/paired.py data --data DIR
    python bench/gate/paired.py run --baseline PYTHON --candidate PYTHON --data DIR --out OUT [--pairs 10]
        [--seconds 20] [--workloads tokens tokens-packed tensor-raw tensor-fbzc fields image image-fields fields-lists
        tensor-lists audio-budget audio-replace patches patches-replace image-tensor vlm zarr]
    python bench/gate/paired.py report OUT [MORE ...]

`data` makes the synthetic datasets (deterministic: the same bytes on every run) and indexes the image folder in
place. The token workloads read `bench/tokens/corpus.py`'s corpora (`--tokens`, `--tokens-small`), warm.

`run` takes two Python interpreters, each with a forebay build installed (two virtual environments). Each
workload first runs once per build to warm the page cache (discarded), then `--pairs` times per build: pair `i`
runs the baseline first when `i` is even and the candidate first when it is odd, each run in a fresh process.
A run times delivery for `--seconds` (and at least 10 batches) after 10 warm-up batches and records:

- the throughput (samples per second over the timed window, the GPU work included: the window ends with a
  device synchronisation);
- the time to the first batch, from building the pipeline;
- the p95 and p99 of the time the loop waited in `next()`;
- the peak device memory of the process (NVML) and the peak resident pinned host memory (CUDA's host mappings in
  `/proc/self/smaps`), sampled every 0.5 s;
- the bytes the lanes' IO schedulers read, and the bytes the process read through system calls (`rchar`);
- the CPU time of the process (every thread, user and system) per sample over the timed window.

`report` prints, per workload, the candidate/baseline throughput ratio with a 95% confidence interval from the
paired log-ratios (Student's t, and a bootstrap of the pairs' mean), and the medians of the other measures for
each build. The gate passes a workload when the ratio is at least 0.98 (within 2%: a rebuild of the same code moves
some workloads by about 1%); a pass whose interval's lower bound is under 0.98 is marked `pass?`, worth a second
run when the medians of the other measures moved too. Runs of the same builds
in several directories (`report OUT MORE ...`) are pooled.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
SCRATCH = Path.home() / ".cache" / "claude-scratch"
WORKLOADS = ["tokens", "tokens-packed", "tensor-raw", "tensor-fbzc", "fields", "image", "image-fields", "fields-lists",
             "tensor-lists", "audio-budget", "audio-replace", "patches", "patches-replace", "image-tensor"]
#: Workloads of paths newer than some baselines (run them by name with --workloads): conversations with images through
#: the image_tiles decoder (needs transformers and SmolVLM's processor), and Zarr windows (needs zarr).
NEW = ["vlm", "zarr"]
GATE = 0.98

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
    if not (data / "tensor-fbzc" / "_forebay").exists():
        # (smooth float16 fields of 4 x 64 x 64, quantised: compress about 3x with the byte-shuffle filter)
        schema = {"latent": writer.Tensor(forebay.DType.FLOAT16, (4, 64, 64), forebay.Codec.FBZC)}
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
                            files={"audio": forebay.index.File()})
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
                            files={"audio": forebay.index.File()})
    if not (data / "volumes" / "_forebay").exists():
        # (32 int16 volumes of 128^3, smooth values and a labelled sphere, in chunks of 32^3; about 130 MB raw)
        from forebay.tools.ingest_volumes import ingest

        def volumes() -> Iterator[tuple[Any, Any, str]]:
            z, y, x = np.meshgrid(*(np.arange(128),) * 3, indexing="ij")
            sphere = ((z - 64) ** 2 + (y - 64) ** 2 + (x - 64) ** 2 < 40**2).astype(np.uint8)
            for i in range(32):
                rng = np.random.default_rng(100 + i)
                v = 200 * np.sin(z / (9 + i % 5)) * np.cos(x / 11) + rng.normal(0, 4, (128, 128, 128))
                yield v.astype(np.int16), sphere, f"case{i}"

        ingest(str(data / "volumes"), volumes(), chunk=32, verbose=False)
    if not (data / "image" / "_forebay").exists():
        forebay.index.files(str(data / "image"), str(images / "**" / "*.JPEG"), path=forebay.index.IMAGE_FOLDER)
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
                            files={"image": forebay.index.File(), "t": forebay.index.File()})
    _make_new(data, images)
    print("data ready in", data)


def _make_new(data: Path, images: Path) -> None:
    """The NEW workloads' data, each when its libraries are installed."""
    import importlib.util
    import json

    import forebay
    import numpy as np

    if importlib.util.find_spec("zarr") and not (data / "zarr" / "windows" / "_forebay").exists():
        # (one float32 array of 730 x 181 x 360 in chunks of 24 x 91 x 90, Zstandard; overlapping 24 x 64 x 64 windows)
        import zarr

        store = data / "zarr" / "store.zarr"
        root = zarr.open_group(str(store), mode="w", zarr_format=3)
        a = root.create_array("t2m", shape=(730, 181, 360), chunks=(24, 91, 90), dtype="float32",
                              dimension_names=("time", "lat", "lon"))
        rng = np.random.default_rng(0)
        for t0 in range(0, 730, 24):
            k = min(24, 730 - t0)
            a[t0:t0 + k] = (288 + rng.normal(0, 0.5, (k, 181, 360))).astype(np.float32)
        forebay.index.zarr(str(data / "zarr" / "windows"), str(store), "t2m",
                           forebay.Window({"time": 24, "lat": 64, "lon": 64}, {"time": 12, "lat": 32, "lon": 32}))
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
        forebay.index.tokenize(str(data / "vlm" / "ds"), str(data / "vlm" / "chat.jsonl"),
                               "HuggingFaceTB/SmolVLM-256M-Instruct", column=forebay.index.Chat(images="images"))


# ------------------------------------------------------------------------------------------- one run


def pipeline(name: str, data: Path, tokens: Path, tokens_small: Path) -> Any:
    import forebay

    if name == "tokens":
        # (docs/guides/language-models.md's table: Shuffle.GLOBAL, seq_len 2048, batches of 32, int64 on the host)
        plan = forebay.Plan(forebay.Dataset(str(tokens / "megatron")), global_batch_size=32, seed=0)
        return forebay.Pipeline(plan).tokens(seq_len=2048).to_numpy()
    if name == "tokens-packed":
        plan = forebay.Plan(forebay.Dataset(str(tokens_small / "megatron")), global_batch_size=32, seed=0)
        return forebay.Pipeline(plan).tokens(seq_len=1023, packing=forebay.DocumentPacking()).to_numpy()
    if name in ("tensor-raw", "tensor-fbzc"):
        plan = forebay.Plan(forebay.Dataset(str(data / name)), global_batch_size=256, seed=0)
        return (forebay.Pipeline(plan).tensor("latent", forebay.DType.FLOAT16, (4, 64, 64))
                .to_torch("cuda:0"))
    if name == "fields":
        plan = forebay.Plan(forebay.Dataset(str(data / "fields")), global_batch_size=8192, seed=0)
        return forebay.Pipeline(plan).fields("uid", "label", "weight", "flag").to_numpy()
    if name == "fields-lists":
        # (a list field beside a scalar one, fields alone)
        plan = forebay.Plan(forebay.Dataset(str(data / "lists")), global_batch_size=8192, seed=0)
        return forebay.Pipeline(plan).fields("uid", "hist").to_numpy()
    if name == "tensor-lists":
        # (a list field placed by the tensor lane beside its tensor, on the GPU)
        plan = forebay.Plan(forebay.Dataset(str(data / "lists")), global_batch_size=4096, seed=0)
        return (forebay.Pipeline(plan).tensor("t", forebay.DType.FLOAT32, (16,)).fields("uid", "hist")
                .to_torch("cuda:0"))
    if name == "audio-budget":
        # (duration buckets and a padded budget of seconds per batch: the shared cost rule's planner)
        plan = forebay.Plan(forebay.Dataset(str(data / "audio" / "ds")), global_batch_size=64, seed=0)
        return (forebay.Pipeline(plan)
                .audio(rate=16000, max_seconds=8.0, buckets=(2, 4, 6), budget=forebay.Budget(seconds=60, flush_epochs=True))
                .to_torch("cuda:0"))
    if name == "audio-replace":
        # (audio-budget's plan over clips of which every 50th does not decode: each replaced, whole, in its batch)
        plan = forebay.Plan(forebay.Dataset(str(data / "audio-replace" / "ds")), global_batch_size=64, seed=0)
        return (forebay.Pipeline(plan)
                .audio(rate=16000, max_seconds=8.0, buckets=(2, 4, 6), budget=forebay.Budget(seconds=60, flush_epochs=True))
                .to_torch("cuda:0", failed_step=forebay.FailedStep.DELIVER))  # (a batch of one failed clip)
    if name in ("patches", "patches-replace"):
        # (64^3 patches of 128^3 volumes, MONAI-style; patches-replace: the patches of every 8th volume fail, each
        # replaced, whole, in its batch)
        forebay._forebay.inject_failures(decode_rows=list(range(3, 32, 8)) if name == "patches-replace" else [])
        plan = forebay.Plan(forebay.Dataset(str(data / "volumes")), global_batch_size=8, seed=0)
        return (forebay.Pipeline(plan).patches(size=(64, 64, 64), samples=4)
                .to_torch("cuda:0", failed_step=forebay.FailedStep.DELIVER))
    if name == "image-tensor":
        # (the join of two lanes over one plan: images beside a tensor column)
        plan = forebay.Plan(forebay.Dataset(str(data / "image-tensor" / "ds")), global_batch_size=128, seed=0)
        return (forebay.Pipeline(plan).image()
                .transform(forebay.RandomResizedCrop(224), forebay.HFlip())
                .tensor("t", forebay.DType.FLOAT32, (16,)).to_torch("cuda:0"))
    if name == "zarr":
        # (overlapping windows of a Zarr v3 array, the decoded pool at 256 MiB)
        plan = forebay.Plan(forebay.Dataset(str(data / "zarr" / "windows")), global_batch_size=32, seed=0)
        return forebay.Pipeline(plan).windows().to_numpy(
            tuning=forebay.Tuning(pools=forebay.tuning.Pools(decoded_pool_mb=256)))
    if name == "vlm":
        # (conversations with images: the image_tiles decoder beside the list fields, on the GPU)
        plan = forebay.Plan(forebay.Dataset(str(data / "vlm" / "ds")), global_batch_size=8, seed=0)
        return (forebay.Pipeline(plan).lane(forebay.Decoder("image_tiles", column=forebay.index.Chat.IMAGES))
                .fields(*forebay.index.Chat.COLUMNS).to_torch("cuda:0"))
    if name in ("image", "image-fields"):
        # (image-fields: the join, the image lane's selection with dataset fields projected from it)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        plan = forebay.Plan(forebay.Dataset(str(data / "image")), global_batch_size=128, seed=0)
        p = (forebay.Pipeline(plan).image()
             .transform(forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize(mean, std)))
        return (p.fields("class", "width", "height") if name == "image-fields" else p).to_torch("cuda:0")
    raise ValueError(name)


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


def one(name: str, data: Path, tokens: Path, tokens_small: Path, seconds: float, warmup: int = 10) -> dict[str, Any]:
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
    pipe = pipeline(name, data, tokens, tokens_small)
    it = pipe.steps()
    _, b = next(it)
    first = time.perf_counter() - t0
    del b
    for _ in range(warmup):
        _, b = next(it)
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
    waits: list[float] = []
    samples = batches = 0
    cpu0 = _cpu()
    start = time.perf_counter()
    while True:
        a = time.perf_counter()
        _, b = next(it)
        waits.append(time.perf_counter() - a)
        samples += _size(b)
        batches += 1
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
    waits.sort()
    q = lambda p: 1e3 * waits[min(len(waits) - 1, int(len(waits) * p))]
    return {"workload": name, "rate": samples / wall, "batches": batches, "first_s": first,
            "wait_p95_ms": q(0.95), "wait_p99_ms": q(0.99), "device_mb": sampler.device / 2**20,
            "pinned_mb": sampler.pinned / 2**20, "io_mb": _io_bytes(dict(stats)) / 1e6,
            "rchar_mb": (_rchar() - r0) / 1e6, "cpu_us": 1e6 * cpu / max(samples, 1), "forebay": forebay.__file__}


# ------------------------------------------------------------------------------------------- pairs


def _spawn(python: str, name: str, a: argparse.Namespace) -> dict[str, Any]:
    cmd = [python, str(HERE), "one", name, "--data", str(a.data), "--tokens", str(a.tokens),
           "--tokens-small", str(a.tokens_small), "--seconds", str(a.seconds)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(Path.home()), timeout=600, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"{python} {name}: {r.stderr[-3000:]}")
    out: dict[str, Any] = json.loads(r.stdout.strip().splitlines()[-1])
    return out


def run(a: argparse.Namespace) -> None:
    a.out.mkdir(parents=True, exist_ok=True)
    log = (a.out / "runs.jsonl").open("a")
    builds = {"baseline": a.baseline, "candidate": a.candidate}
    for name in a.workloads:
        for side in ("baseline", "candidate"):  # (warm the page cache; discarded)
            _spawn(builds[side], name, a)
        for i in range(a.pairs):
            order = ("baseline", "candidate") if i % 2 == 0 else ("candidate", "baseline")
            for side in order:
                r = _spawn(builds[side], name, a)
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    paths: Callable[[argparse.ArgumentParser], None] = lambda p: (
        p.add_argument("--data", type=Path, default=SCRATCH / "rev3" / "gate-data"),
        p.add_argument("--tokens", type=Path, default=SCRATCH / "tokbench" / "full"),
        p.add_argument("--tokens-small", type=Path, default=SCRATCH / "tokbench" / "small"),
        p.add_argument("--images", type=Path, default=SCRATCH / "datasets" / "imagenette" / "imagenette500"),
        p.add_argument("--seconds", type=float, default=20.0))  # type: ignore[func-returns-value]
    d = sub.add_parser("data")
    paths(d)
    o = sub.add_parser("one")
    o.add_argument("workload", choices=WORKLOADS + NEW)
    paths(o)
    r = sub.add_parser("run")
    paths(r)
    r.add_argument("--baseline", required=True)
    r.add_argument("--candidate", required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--pairs", type=int, default=10)
    r.add_argument("--workloads", nargs="+", default=WORKLOADS, choices=WORKLOADS + NEW)
    rp = sub.add_parser("report")
    rp.add_argument("out", type=Path)
    rp.add_argument("more", type=Path, nargs="*", help="more run directories of the same builds, pooled")
    a = ap.parse_args()
    if a.cmd == "data":
        make_data(a.data, a.images)
    elif a.cmd == "one":
        print(json.dumps(one(a.workload, a.data, a.tokens, a.tokens_small, a.seconds)))
    elif a.cmd == "run":
        run(a)
    else:
        report(a.out, tuple(a.more))


if __name__ == "__main__":
    sys.exit(main())
