"""Expected schedules: what a build delivers, step by step, recorded so that a later build can be checked against it.

    python bench/gate/schedules.py list [--group GROUP]
    python bench/gate/schedules.py capture --out DIR [--cases PATTERN ...] [--steps 8] [--fixtures DIR] [--zoo DIR]
        [--manifests DIR]
    python bench/gate/schedules.py compare OLD NEW [--rtol 0.01] [--atol 0.5]
    python bench/gate/schedules.py digest DIR

A *case* is a named pipeline: every gate workload (`paired.py`'s, on its gate data), every executor of the
conformance suite (`python/tests/test_conformance.py`) on the CPU and on the GPU, the design review's probes and
every zoo entry whose data is present. `capture` runs each case in a fresh process of the interpreter that runs it
(the build under test) and writes `DIR/<case>.jsonl`:

- a header: the case, its group, the build, a hash of the case's definition, each epoch's step count, the planned
  rows of the first steps (`Plan.view`) and the identity of the case's data (`forebay._resume.data_identity`);
- one line per delivered step, for the first `--steps` steps of epochs 0 and 1 (every step of the epochs a case
  names, for the cases whose epochs are short), then for a resume: a pipeline built afresh loads the state saved
  halfway through epoch 0 and delivers the rest of those steps. A line holds the step and, per batch entry, its
  kind, type, dtype, shape and device, a SHA-256 of its bytes, and either its values (small integer entries, such
  as `row`, `position`, `epoch` and `draw`) or summary statistics (floating-point and decoded media entries);
- a footer: whether the resume delivered the same steps, whether the delivered rows match the planned ones, and the
  case's digests.

An entry is *exact* (its digest must match) unless it holds floating-point values or decoded media (`TOLERANT`),
which match when their dtype and shape match and their statistics agree within `--rtol` and `--atol`. A case's
`schedule` digest covers its exact entries and its step counts; its `fixture` digest covers its data's identity.
`DIR/digest.json` holds every case's digests and two digests over all of them: two builds that deliver the same
samples from the same data have the same digests, which `compare` checks before any performance comparison.

`--manifests DIR` copies each local dataset's manifest directory (`_forebay`) that a case reads into
`DIR/<path of the dataset>/_forebay`, once, so the indexes the schedules were captured from are kept when the
datasets are indexed again.

`compare OLD NEW` reports, per case, the first step and entry that differ (exit status 1), a case missing from NEW
(2), or that every case agrees (0).
"""

from __future__ import annotations

import argparse
import contextlib
import fnmatch
import hashlib
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import time
import wave
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
import paired

SCRATCH = Path.home() / ".cache" / "claude-scratch"
#: Entries whose values may move within a tolerance between builds that deliver the same samples: decoded media
#: (pixels, audio samples, heatmaps). Every floating-point entry is tolerant too.
TOLERANT = frozenset({"image", "images", "video", "audio", "frames", "heatmap", "heatmaps", "target"})
#: Integer entries up to this many elements are recorded as values, not only digests.
VALUES_UP_TO = 4096
#: Entries whose values are recorded whatever their size: they say which samples a step holds.
IDENTITY = frozenset({"row", "position", "epoch", "draw"})
#: The format of the files `capture` writes: bump it when a recorded field changes meaning.
FORMAT = 1


class Group(str, Enum):
    """Where a case comes from."""

    GATE = "gate"
    CONFORMANCE = "conformance"
    PROBE = "probe"
    ZOO = "zoo"


@dataclass(frozen=True)
class Paths:
    """Where the cases' data lives."""

    data: Path = SCRATCH / "rev3" / "gate-data"
    tokens: Path = SCRATCH / "tokbench" / "full"
    tokens_small: Path = SCRATCH / "tokbench" / "small"
    #: The conformance datasets and the probes' datasets, made on first use.
    fixtures: Path = SCRATCH / "m5-fixtures" / "data"
    #: The zoo's data root (`zoo/entries.py`).
    zoo: Path = SCRATCH


#: A case's pipeline from the data paths, the world size and the rank.
Build = Callable[[Paths, int, int], Any]


@dataclass(frozen=True)
class Case:
    """A pipeline whose schedule is recorded.

    Attributes:
        group: Where it comes from.
        build: The pipeline, from the data paths, the world size and the rank.
        epochs: The epochs recorded.
        steps: The steps recorded per epoch; `None` records every step (short epochs).
        resume_ranks: The ranks the resume loads the saved state onto. Above 1, their halves of each step are
            joined and compared with the straight step, entry by entry.
        needs: Paths that must exist for the case to run (a zoo entry's data)."""

    group: Group
    build: Build
    epochs: tuple[int, ...] = (0, 1)
    steps: int | None = 8
    resume_ranks: int = 1
    needs: tuple[Path, ...] = ()


CASES: dict[str, Case] = {}


def definition_hash(case: Case) -> str:
    """A hash of the code that builds a case's pipeline."""
    fn = case.build
    src = [inspect.getsource(getattr(fn, "__wrapped__", fn))]
    for c in getattr(fn, "__closure__", None) or ():
        v = c.cell_contents
        src.append(inspect.getsource(v) if callable(v) and hasattr(v, "__code__") else repr(v))
    return hashlib.sha256("\n".join(src).encode()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------- gate workloads


def _gate(name: str) -> Build:
    def build(p: Paths, world: int, rank: int) -> Any:
        return paired.pipeline(name, p.data, p.tokens, p.tokens_small)

    build.__wrapped__ = paired.PIPELINES[name]  # type: ignore[attr-defined]
    return build


for _n in paired.WORKLOADS + paired.NEW:
    CASES[f"gate-{_n}"] = Case(Group.GATE, _gate(_n))

# ------------------------------------------------------------------------------------------- conformance


def _conformance_module() -> Any:
    tests = str(REPO / "python" / "tests")
    if tests not in sys.path:
        sys.path.insert(0, tests)
    import test_conformance

    return test_conformance


@contextlib.contextmanager
def _exclusive(path: Path) -> Iterator[None]:
    """Hold an exclusive lock on `path`'s sibling lock file: one process (or thread) at a time makes `path`.

    Cases run in parallel (`capture --jobs`), and several may need one dataset or manifest copy."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / f".{path.name}.lock").open("w") as f:
        if sys.platform == "win32":
            import msvcrt

            while True:
                try:
                    msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)  # (retries for 10 s, then raises: wait again)
                    break
                except OSError:
                    continue
            try:
                yield
            finally:
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)


def conformance_dataset(root: Path, name: str) -> str:
    """The conformance suite's dataset `name` under `root`, made once (a marker file names its location)."""
    d = root / name
    marker = d / ".made"
    with _exclusive(d):
        if marker.exists():
            return marker.read_text()
        tc = _conformance_module()
        if d.exists():
            shutil.rmtree(d)  # (a build that stopped half way)
        d.mkdir(parents=True)
        uri = getattr(tc.Data, f"_{name}")(d)
        marker.write_text(uri)
        return str(uri)


def _conformance(name: str, device: str) -> Build:
    def build(p: Paths, world: int, rank: int) -> Any:
        import forebay

        tc = _conformance_module()
        ds, make, _, batch = tc.EXECUTORS[name]
        plan = forebay.Plan(forebay.Dataset(conformance_dataset(p.fixtures / "conformance", ds)),
                            global_batch_size=batch * world, seed=3, last=forebay.Last.PARTIAL, world_size=world,
                            rank=rank, units=tc.UNITS.get(name, forebay.Rows()))
        pipe = make(plan)
        return pipe.to_numpy() if device == "cpu" else pipe.to_torch("cuda:0")

    return build


def _conformance_cases() -> None:
    import ast

    # (the executors and their devices, read from the test module's source: importing it needs pytest)
    src = (REPO / "python" / "tests" / "test_conformance.py").read_text()
    tree = ast.parse(src)
    names: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "EXECUTORS":
            assert isinstance(node.value, ast.Dict)
            names = [str(k.value) for k in node.value.keys if isinstance(k, ast.Constant)]
    for name in names:
        for device in ("cpu", "cuda"):
            if device == "cuda" and name in ("fields", "fields-lists", "python"):
                continue
            CASES[f"conformance-{name}-{device}"] = Case(Group.CONFORMANCE, _conformance(name, device), steps=None)


_conformance_cases()

# ------------------------------------------------------------------------------------------- probes


def _made(d: Path, make: Callable[[Path], None]) -> Path:
    """`d`, made by `make` once (a marker file says it is complete)."""
    with _exclusive(d):
        if not (d / ".made").exists():
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
            make(d)
            (d / ".made").write_text("")
    return d


def _window_data(d: Path) -> None:
    """32 rows: a solid 16 x 16 PNG of grey i and a 256 KiB file of byte i (the windowed join of the review)."""
    import forebay
    from PIL import Image

    rows = []
    for i in range(32):
        Image.new("RGB", (16, 16), (i, i, i)).save(d / f"{i}.png")
        (d / f"{i}.bin").write_bytes(bytes([i]) * (256 * 1024))
        rows.append({"image": str(d / f"{i}.png"), "mask": str(d / f"{i}.bin")})
    forebay.index.table(str(d / "ds"), rows, files={k: forebay.index.File() for k in ("image", "mask")})


def _window(joined: bool) -> Build:
    def build(p: Paths, world: int, rank: int) -> Any:
        import forebay

        d = _made(p.fixtures / "probe-window", _window_data)
        plan = forebay.Plan(forebay.Dataset(str(d / "ds")), global_batch_size=4 * world, seed=0, world_size=world,
                            rank=rank, window=forebay.StorageWindow(reuse=1, pool_mb=2, block_mb=1))
        sources: list[Any] = [forebay.Image()]
        if joined:
            sources.append(forebay.Tensor("mask", dtype=forebay.DType.UINT8, shape=(256 * 1024,)))
        return forebay.Pipeline(plan, *sources).transform(forebay.Resize((16, 16))).to_numpy()

    return build


def _megatron(path: Path, ids: Any, docs: list[int]) -> None:
    """A Megatron .bin / .idx pair (index version 1) of uint16 `ids` split into documents of `docs` tokens."""
    import struct

    path.with_suffix(".bin").write_bytes(ids.tobytes())
    lens = np.asarray(docs, np.int32)
    ptrs = np.concatenate([[0], np.cumsum(lens[:-1].astype(np.int64) * ids.itemsize)]).astype(np.int64)
    head = b"MMIDIDX\x00\x00" + struct.pack("<Q", 1) + bytes([8]) + struct.pack("<QQ", len(docs), len(docs) + 1)
    doc_idx = np.arange(len(docs) + 1, dtype=np.int64)
    path.with_suffix(".idx").write_bytes(head + lens.tobytes() + ptrs.tobytes() + doc_idx.tobytes())


def _packed_data(d: Path) -> None:
    """Documents of 6, 6, 4 and 4 tokens (ids 0 to 19), indexed: the packed SFT probe of the review."""
    import forebay

    _megatron(d / "a", np.arange(20, dtype=np.uint16), [6, 6, 4, 4])
    forebay.index.tokens(str(d / "ds"), str(d / "a.bin"))


def _packed(seed: int) -> Build:
    def build(p: Paths, world: int, rank: int) -> Any:
        import forebay

        d = _made(p.fixtures / "probe-packed", _packed_data)
        plan = forebay.Plan(forebay.Dataset(str(d / "ds")), global_batch_size=world, seed=seed, world_size=world,
                            rank=rank, last=forebay.Last.PARTIAL, shuffle=forebay.Blocks(1, 2),
                            units=forebay.TokenWindows(9, packing=forebay.DocumentPacking(pad_id=99)))
        return forebay.Pipeline(plan, forebay.Tokens(loss_mask=True)).to_numpy()

    return build


#: The audio budget probe's clip durations, in seconds, in row order.
AUDIO_SECONDS = [0.10, 0.10, 0.10, 0.25] * 3


def _audio_data(d: Path) -> None:
    """12 mono 8 kHz WAV clips of `AUDIO_SECONDS` (a sine of 100 * (i + 1) Hz), indexed with their durations."""
    import forebay

    paths = []
    for i, s in enumerate(AUDIO_SECONDS):
        n = round(8000 * s)
        x = (3000 * np.sin(2 * np.pi * 100 * (i + 1) * np.arange(n) / 8000)).astype("<i2")
        path = d / f"{i:02d}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(x.tobytes())
        paths.append(str(path))
    forebay.index.table(str(d / "ds"), {"audio": paths, "duration": AUDIO_SECONDS, "label": list(range(12))},
                        files={"audio": forebay.index.File()})


def _audio_budget(p: Paths, world: int, rank: int) -> Any:
    import forebay

    d = _made(p.fixtures / "probe-audio", _audio_data)
    plan = forebay.Plan(forebay.Dataset(str(d / "ds")), global_batch_size=12, seed=1, world_size=world, rank=rank,
                        units=forebay.Spans(max_seconds=0.25), batching=forebay.Budget(seconds=0.5),
                        last=forebay.Last.PARTIAL)
    return forebay.Pipeline(plan, forebay.Audio(rate=8000)).to_numpy()


def _audio_rank(rank: int) -> Build:
    def build(p: Paths, world: int, r: int) -> Any:
        return _audio_budget(p, 2, rank)

    build.__wrapped__ = _audio_budget  # type: ignore[attr-defined]
    return build


def _noise_data(d: Path) -> None:
    """32 rows of 32 x 24 RGB noise PNGs (seeded by the row) with a label of row % 4."""
    import forebay
    from PIL import Image

    paths = []
    for i in range(32):
        a = np.random.default_rng(i).integers(0, 256, (24, 32, 3), dtype=np.uint8)
        Image.fromarray(a).save(d / f"{i:02d}.png")
        paths.append(str(d / f"{i:02d}.png"))
    forebay.index.table(str(d / "ds"), {"image": paths, "label": [i % 4 for i in range(32)]},
                        files={"image": forebay.index.File()})


def _resume_ranks(p: Paths, world: int, rank: int) -> Any:
    import forebay

    # (a global batch of 8 whatever the world size: one rank's state loads onto two ranks of 4)
    d = _made(p.fixtures / "probe-noise", _noise_data)
    plan = forebay.Plan(forebay.Dataset(str(d / "ds")), global_batch_size=8, seed=0, world_size=world, rank=rank)
    return (forebay.Pipeline(plan, forebay.Image()).transform(forebay.RandomResizedCrop(16), forebay.HFlip())
            .to_numpy())


CASES["probe-window-image"] = Case(Group.PROBE, _window(False))
CASES["probe-window-joined"] = Case(Group.PROBE, _window(True))
CASES["probe-packed-seed0"] = Case(Group.PROBE, _packed(0), epochs=(0, 1, 2), steps=None)
CASES["probe-packed-seed1"] = Case(Group.PROBE, _packed(1), epochs=(0, 1, 2), steps=None)
CASES["probe-audio-budget"] = Case(Group.PROBE, _audio_budget, epochs=(0, 1, 2, 3), steps=None)
CASES["probe-audio-budget-rank0"] = Case(Group.PROBE, _audio_rank(0), epochs=(0, 1, 2, 3), steps=None)
CASES["probe-audio-budget-rank1"] = Case(Group.PROBE, _audio_rank(1), epochs=(0, 1, 2, 3), steps=None)
CASES["probe-resume-ranks"] = Case(Group.PROBE, _resume_ranks, steps=4, resume_ranks=2)

# ------------------------------------------------------------------------------------------- zoo


def _zoo_loader(entry: str) -> Any:
    """`zoo/<entry>/forebay_loader.py`, imported with its directory on the path (its siblings import each other)."""
    import importlib

    d = str(REPO / "zoo" / entry)
    if d not in sys.path:
        sys.path.insert(0, d)
    return importlib.import_module("forebay_loader")


def _zoo_args(entry: str, root: Path) -> list[str]:
    sys.path.insert(0, str(REPO / "zoo"))
    import entries

    out: list[str] = entries.args(entry, str(root))
    return out


#: Each zoo entry's pipeline as its `bench.py` measures it as-is (the first forebay loader of its comparison), from
#: the entry's bench arguments (`zoo/entries.py`).
ZOO: dict[str, Callable[[Any, list[str]], Any]] = {
    "image_cls_timm": lambda L, a: L.pipeline(a[1], batch=256, num_classes=len(
        [d for d in os.listdir(a[0]) if os.path.isdir(os.path.join(a[0], d))])),
    "clip_wds": lambda L, a: L.pipeline(a[0], 256, train=True, tokenizer=__import__("open_clip").get_tokenizer(
        "ViT-B-32")),
    "metric_learning": lambda L, a: _metric_learning(a[1]),
    "detection_lvis": lambda L, a: L.train_pipeline(a[0], 16),
    "detection_yolo": lambda L, a: L.pipeline(a[0], a[1], batch=16),
    "sd_kohya": lambda L, a: L.pipeline(a[0], 8).transform(_normalize_half()),
    "landmarks_rwsa": lambda L, a: L.pipeline(a[0], a[1], batch=32),
    "cinic10_lance": lambda L, a: L.pipeline(a[0], batch=64),
    "flickr8k_clip": lambda L, a: L.pipeline(a[0], _flickr_tokenizer(), batch=__import__("reference").Config.bs),
    "flow_raft": lambda L, a: L.pipeline(a[1], batch=6),
    "medical_monai": lambda L, a: L.pipeline(os.path.join(a[1], "spleen8-thr"), batch=8),
    "video_multiview": lambda L, a: L.pipeline(a[1], 2),
    "faces_star": lambda L, a: L.pipeline(a[0], a[1], batch=8, frames=8, size=256),
    "lerobot_pusht": lambda L, a: L.pipeline(a[1], batch=64),
    "s2v_talkverse": lambda L, a: _s2v(L, a),
    "asr_lhotse": lambda L, a: _asr(L, a),
    "av2_cbgs": lambda L, a: _av2(L, a),
    "ava256": lambda L, a: L.pipeline(a[1], a[0], sorted(f[3:-4] for f in os.listdir(os.path.join(a[0], "image"))
                                                       if f.endswith(".zip")), batch=16),
    "mnist_from_loader": lambda L, a: L.pipeline(a[1], batch=64),
    "lm_nanogpt": lambda L, a: L.pipeline(os.path.join(a[0], "train"), batch=12, block_size=1024),
    "lm_megatron": lambda L, a: L.pipeline(os.path.join(a[0], "train"), batch=8, seq=1024),
    "sft_trl": lambda L, a: L.pipeline(a[2], batch=8, blocks=True),
}


def _normalize_half() -> Any:
    import forebay

    return forebay.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


def _metric_learning(uri: str) -> Any:
    import forebay

    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    plan = forebay.Plan(forebay.Dataset(uri), global_batch_size=256, seed=0, weights=forebay.Balance("label"),
                        rule=forebay.PerBatch("label", k=4), epoch_size=10**7,
                        window=forebay.StorageWindow(reuse=8, pool_mb=256, block_mb=16))
    return (forebay.Pipeline(plan, forebay.Image())
            .transform(forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize(mean, std)))


def _flickr_tokenizer() -> Any:
    import reference
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(reference.Config.text_encoder_model)


def _s2v(L: Any, a: list[str]) -> Any:
    import forebay

    return L.pipeline(os.path.join(a[0], "forebay"), a[1], batch=1, seed=0, decode=forebay.VideoDecode.NVDEC,
                      tuning=forebay.Tuning(video=forebay.tuning.Video(sessions=1)))


def _asr(L: Any, a: list[str]) -> Any:
    import forebay
    import reference

    # (Lhotse's duration bins of the dataset's durations, as check.py takes them)
    d = np.asarray(forebay.Pipeline(forebay.Plan(forebay.Dataset(a[0]), global_batch_size=1), forebay.Audio())
                   .attributes().values["duration"])
    return L.pipeline(a[0], reference.edges(d, 10), 200.0)


def _av2(L: Any, a: list[str]) -> Any:
    with open(os.path.join(a[0], "av2_meta.json")) as f:
        meta = json.load(f)
    return L.pipeline(a[0], meta["cats"], len(meta["names"]), batch=4)


#: The zoo entries' arguments that are datasets the case reads (the rest are reference checkouts and primed copies).
ZOO_NEEDS: dict[str, tuple[int, ...]] = {
    "image_cls_timm": (0, 1), "clip_wds": (0,), "metric_learning": (1,), "detection_lvis": (0,),
    "detection_yolo": (0, 1), "sd_kohya": (0,), "landmarks_rwsa": (0, 1), "cinic10_lance": (0,),
    "flickr8k_clip": (0,), "flow_raft": (1,), "medical_monai": (1,), "video_multiview": (1,), "faces_star": (0, 1),
    "lerobot_pusht": (0, 1), "s2v_talkverse": (0, 1), "asr_lhotse": (0,), "av2_cbgs": (0,), "ava256": (0, 1),
    "mnist_from_loader": (1,), "lm_nanogpt": (0,), "lm_megatron": (0,), "sft_trl": (2,),
}


def _zoo(entry: str) -> Build:
    def build(p: Paths, world: int, rank: int) -> Any:
        loader = _zoo_loader(entry)
        return ZOO[entry](loader, _zoo_args(entry, p.zoo)).to_torch("cuda:0")

    build.__wrapped__ = ZOO[entry]  # type: ignore[attr-defined]
    return build


for _e in ZOO:
    CASES[f"zoo-{_e}"] = Case(Group.ZOO, _zoo(_e))

# ------------------------------------------------------------------------------------------- recording


def _host(v: Any) -> Any:
    """A batch entry on the host: NumPy arrays stay, tensors move (bfloat16 kept as its raw 16-bit words)."""
    if hasattr(v, "detach"):
        t = v.detach().cpu()
        if str(t.dtype) == "torch.bfloat16":
            import torch

            return t.view(torch.int16).numpy()
        return t.numpy()
    return v


def _is_tolerant(key: str, a: Any) -> bool:
    return bool(a.dtype.kind in "fc" or key.split(".")[-1] in TOLERANT)


#: Elements per chunk when `_stats` walks a large array (no float64 copy of the whole array).
_STATS_CHUNK = 1 << 22


def _stats(a: Any) -> dict[str, float]:
    """The finite values' mean, std, min, max and mean absolute value, and the count of non-finite values.

    Small integer arrays are counted by value (exact, one pass); others are read in chunks whose moments are merged,
    so a video clip's statistics need no float64 copy of the clip."""
    x = np.ascontiguousarray(a).reshape(-1)
    if x.dtype.kind in "biu" and x.dtype.itemsize <= 2:
        lo = int(x.min()) if x.size else 0
        counts = np.bincount((x.astype(np.int64) - lo) if lo or x.dtype.kind == "b" else x, minlength=1)
        vals = np.arange(len(counts), dtype=np.float64) + lo
        n = int(counts.sum())
        if not n:
            return {"nonfinite": 0}
        w = counts.astype(np.float64)
        mean = float((w * vals).sum() / n)
        present = vals[counts > 0]
        return {"mean": mean, "std": float(np.sqrt((w * (vals - mean) ** 2).sum() / n)), "min": float(present[0]),
                "max": float(present[-1]), "absmean": float((w * np.abs(vals)).sum() / n), "nonfinite": 0}
    n, mean, m2, absum, nonfinite = 0, 0.0, 0.0, 0.0, 0
    lo_v, hi_v = math.inf, -math.inf
    for i in range(0, x.size, _STATS_CHUNK):
        c = x[i:i + _STATS_CHUNK].astype(np.float64)
        finite = np.isfinite(c)
        if not finite.all():
            nonfinite += int((~finite).sum())
            c = c[finite]
        if not c.size:
            continue
        cm = float(c.mean())
        cm2 = float(((c - cm) ** 2).sum())
        k = c.size
        d = cm - mean
        tot = n + k
        mean += d * k / tot
        m2 += cm2 + d * d * n * k / tot
        n = tot
        absum += float(np.abs(c).sum())
        lo_v, hi_v = min(lo_v, float(c.min())), max(hi_v, float(c.max()))
    if not n:
        return {"nonfinite": nonfinite}
    return {"mean": mean, "std": math.sqrt(m2 / n), "min": lo_v, "max": hi_v, "absmean": absum / n,
            "nonfinite": nonfinite}


def _digest(a: Any) -> str:
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(f"{a.dtype.str}{a.shape}".encode())
    h.update(a.view(np.uint8).reshape(-1) if a.size else b"")
    return h.hexdigest()[:24]


def describe(key: str, v: Any) -> dict[str, Any]:
    """One batch entry: what it is, and its content as a digest, plus its values (small integer entries) or its
    statistics (tolerant entries)."""
    out: dict[str, Any] = {"type": type(v).__name__}
    device = getattr(v, "device", None)
    if device is not None and not isinstance(v, np.ndarray):
        out["device"] = str(device)
    h = _host(v)
    if isinstance(h, np.ndarray):
        if h.dtype == object:
            out.update(kind="objects", shape=list(h.shape), value=_jsonable(h.tolist()))
            out["digest"] = hashlib.sha256(json.dumps(out["value"], sort_keys=True).encode()).hexdigest()[:24]
            out["exact"] = True
            return out
        out.update(kind="array", dtype=str(h.dtype) if not (hasattr(v, "dtype") and "bfloat16" in str(v.dtype))
                   else "bfloat16", shape=list(h.shape), digest=_digest(h))
        out["exact"] = not _is_tolerant(key, h)
        if out["exact"] and (h.size <= VALUES_UP_TO or key in IDENTITY):
            out["values"] = h.tolist()
        elif not out["exact"]:
            out["stats"] = _stats(h)
        return out
    out.update(kind="value", value=_jsonable(h), exact=True)
    out["digest"] = hashlib.sha256(json.dumps(out["value"], sort_keys=True).encode()).hexdigest()[:24]
    return out


def _jsonable(v: Any) -> Any:
    if isinstance(v, (bool, int, str)) or v is None:
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else repr(v)
    if isinstance(v, bytes):
        return {"bytes": hashlib.sha256(v).hexdigest()[:24], "len": len(v)}
    if isinstance(v, (np.integer, np.floating, np.bool_)):
        return _jsonable(v.item())
    if isinstance(v, np.ndarray):
        return _jsonable(v.tolist())
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, Enum):
        return str(v.value)
    return repr(v)


def _flatten(batch: dict[str, Any], prefix: str = "") -> Iterator[tuple[str, Any]]:
    for k in sorted(batch, key=str):
        v = batch[k]
        if isinstance(v, dict):
            yield from _flatten(v, f"{prefix}{k}.")
        elif isinstance(v, (list, tuple)) and v and (hasattr(v[0], "detach") or isinstance(v[0], np.ndarray)):
            for i, x in enumerate(v):
                yield f"{prefix}{k}.{i}", x
        else:
            yield f"{prefix}{k}", v


def record_step(step: int, batch: dict[str, Any]) -> dict[str, Any]:
    """One delivered step: the step and each entry's description."""
    return {"step": int(step), "entries": {k: describe(k, v) for k, v in _flatten(batch)}}


def _exact_view(rec: dict[str, Any]) -> dict[str, Any]:
    """The parts of a step that must match exactly: the step, every entry's kind, dtype and shape, and the digests of
    the exact entries."""
    return {"step": rec["step"], "entries": {k: {f: e.get(f) for f in ("kind", "dtype", "shape")}
                                             | ({"digest": e["digest"]} if e["exact"] else {})
                                             for k, e in rec["entries"].items()}}


def _preview(pipe: Any, first: int, steps: int) -> dict[str, Any]:
    try:
        view = pipe.plan.view(steps=steps, start=first)
    except Exception as e:  # noqa: BLE001 (a pipeline without a preview: recorded as such)
        return {"error": f"{type(e).__name__}: {e}"[:300]}
    s = view.samples
    if "step" not in s or "row" not in s:
        return {"error": f"no step and row columns: {sorted(s)}"}
    rows: dict[int, list[int]] = {}
    for t, r in zip(s["step"].tolist(), s["row"].tolist()):
        rows.setdefault(int(t), []).append(int(r))
    return {"rows": {str(k): v for k, v in sorted(rows.items())}}


def _counts(pipe: Any, epochs: Sequence[int]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for e in epochs:
        try:
            out[str(e)] = list(pipe.plan.epoch_bounds(e))
        except Exception as ex:  # noqa: BLE001 (a pipeline without epoch bounds)
            out[str(e)] = f"{type(ex).__name__}: {ex}"[:200]
    return out


def _data_identity(pipe: Any) -> dict[str, Any]:
    from forebay import _resume

    plan = pipe.plan
    src = plan.dataset
    uri = getattr(src, "uri", None) or getattr(src, "path", None)
    try:
        ident = _resume.data_identity(plan)
    except Exception as e:  # noqa: BLE001 (a source without an identity)
        ident = f"{type(e).__name__}: {e}"[:200]
    return {"source": str(uri), "identity": ident}


def _take(gen: Any, n: int | None, at: int | None = None,
          on: Callable[[], None] | None = None) -> list[tuple[int, dict[str, Any]]]:
    """Up to `n` steps of `gen` (every step when `n` is None), as host batches; calls `on` after delivering `at`
    steps."""
    out = []
    try:
        for step, b in gen:
            out.append((int(step), {k: _host(v) if not isinstance(v, dict) else v for k, v in b.items()}))
            if at is not None and on is not None and len(out) == at:
                on()
            if n is not None and len(out) >= n:
                break
    finally:
        gen.close()
    return out


def _join_ranks(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """The ranks' halves of one step joined along the sample axis (per-sample arrays), counts summed."""
    joined: dict[str, Any] = {}
    sizes = [len(np.asarray(p["position"])) for p in parts]
    for k in parts[0]:
        vs = [p[k] for p in parts]
        if all(isinstance(v, np.ndarray) and v.ndim and len(v) == n for v, n in zip(vs, sizes)):
            joined[k] = np.concatenate(vs)
        elif all(isinstance(v, (int, np.integer)) for v in vs):
            joined[k] = int(sum(int(v) for v in vs))
        else:
            joined[k] = vs[0]
    return joined


def capture_case(name: str, paths: Paths, steps: int | None = None) -> Iterator[dict[str, Any]]:
    """Run case `name` and yield its header, its step records and its footer."""
    import warnings

    warnings.simplefilter("ignore", RuntimeWarning)
    case = CASES[name]
    n = case.steps if steps is None or case.steps is None else steps
    pipe = case.build(paths, 1, 0)
    epochs = case.epochs
    bounds = _counts(pipe, epochs)
    first0 = bounds["0"][0] if isinstance(bounds["0"], list) else 0
    preview = _preview(pipe, first0, n if n is not None else (bounds["0"][1] - first0
                                                                  if isinstance(bounds["0"], list) else 8))
    yield {"header": {"case": name, "group": case.group.value, "format": FORMAT, "build": paired.build_info(),
                      "definition": definition_hash(case), "epochs": list(epochs), "steps": n,
                      "epoch_bounds": bounds, "preview": preview, "data": _data_identity(pipe)}}
    recs: dict[int, dict[str, Any]] = {}  # (epoch 0's step records)
    hosts: dict[int, dict[str, Any]] = {}  # (epoch 0's batches, kept to join the ranks' halves of a resume)
    state: dict[str, Any] = {}
    order: list[int] = []
    delivered: dict[str, list[int]] = {}
    length = bounds["0"][1] - bounds["0"][0] if isinstance(bounds["0"], list) else None
    total = (n if length is None else min(n, length)) if n is not None else (length or 0)
    half = max(1, total // 2) if total > 1 else None
    for e in epochs:
        if e == 0:

            def save() -> None:
                state["state"] = pipe.state_dict()

            got = _take(pipe.epoch(0), n, half, save)
        else:
            got = _take(pipe.epoch(e), n)
        delivered[str(e)] = [len(np.asarray(b["position"])) if "position" in b else -1 for _, b in got]
        for step, b in got:
            rec = record_step(step, b)
            if e == 0:
                recs[step] = rec
                order.append(step)
                if case.resume_ranks > 1:
                    hosts[step] = b
            yield {"phase": f"epoch{e}", **rec}
    footer: dict[str, Any] = {"delivered": delivered}
    if "state" in state and half is not None:
        tail = order[half:]
        if case.resume_ranks == 1:
            again = case.build(paths, 1, 0)
            again.load_state_dict(state["state"])
            got = _take(again.epoch(0), len(tail))
            agrees = [s for s, _ in got] == tail
            for step, b in got:
                rec = record_step(step, b)
                yield {"phase": "resume", **rec}
                agrees = agrees and step in recs and _digests(rec) == _digests(recs[step])
        else:
            parts = []
            for r in range(case.resume_ranks):
                p = case.build(paths, case.resume_ranks, r)
                p.load_state_dict(state["state"])
                parts.append(_take(p.epoch(0), len(tail)))
            agrees = all([s for s, _ in g] == tail for g in parts)
            for i, step in enumerate(tail[:min(len(g) for g in parts)]):
                rec = record_step(step, _join_ranks([g[i][1] for g in parts]))
                yield {"phase": f"resume-{case.resume_ranks}-ranks", **rec}
                # (the straight batch with only the entries the ranks deliver, joined the same way)
                ref = record_step(step, _join_ranks([hosts[step]]))
                agrees = agrees and _digests(rec) == _digests(ref)
        footer["resume"] = {"at": order[half - 1] + 1, "steps": len(tail), "ranks": case.resume_ranks,
                            "agrees": bool(agrees)}
    if "rows" in preview:
        # (a clip's `row` holds one row per frame; the preview names the clip by its first)
        rows = {str(s): [r[0] if isinstance(r, list) else r for r in recs[s]["entries"]["row"]["values"]]
                for s in order if "values" in recs[s]["entries"].get("row", {})}
        footer["preview_agrees"] = bool(rows) and all(preview["rows"].get(k, []) == v for k, v in rows.items())
    yield {"footer": footer}


def _digests(rec: dict[str, Any]) -> dict[str, str]:
    return {k: e["digest"] for k, e in rec["entries"].items()}


def schedule_digest(lines: list[dict[str, Any]]) -> str:
    """A digest of a case's exact schedule: per recorded step its exact view, and the epochs' step bounds."""
    h = hashlib.sha256()
    for ln in lines:
        if "header" in ln:
            h.update(json.dumps(ln["header"]["epoch_bounds"], sort_keys=True).encode())
        elif "phase" in ln:
            h.update(ln["phase"].encode() + json.dumps(_exact_view(ln), sort_keys=True).encode())
    return h.hexdigest()[:24]


def fixture_digest(lines: list[dict[str, Any]]) -> str:
    """A digest of a case's data: its identity (`forebay._resume.data_identity`) and location."""
    return hashlib.sha256(json.dumps(lines[0]["header"]["data"], sort_keys=True).encode()).hexdigest()[:24]


def read_case(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def digest_dir(out: Path) -> dict[str, Any]:
    """Every case's digests in `out`, and two over all of them; written to `out/digest.json`."""
    cases: dict[str, Any] = {}
    for p in sorted(out.glob("*.jsonl")):
        lines = read_case(p)
        if not lines or "footer" not in lines[-1]:
            continue
        cases[p.stem] = {"schedule": schedule_digest(lines), "fixture": fixture_digest(lines),
                         "definition": lines[0]["header"]["definition"]}
    both = "".join(f"{k}:{v['schedule']}\n" for k, v in sorted(cases.items()))
    fixtures = "".join(f"{k}:{v['fixture']}\n" for k, v in sorted(cases.items()))
    d = {"cases": cases, "schedule": hashlib.sha256(both.encode()).hexdigest()[:24],
         "fixture": hashlib.sha256(fixtures.encode()).hexdigest()[:24]}
    (out / "digest.json").write_text(json.dumps(d, indent=1))
    return d


# ------------------------------------------------------------------------------------------- manifests


def keep_manifest(source: str, into: Path) -> Path | None:
    """Copy a local dataset's manifest directory (`<source>/_forebay`) to `into/<source>/_forebay`, once."""
    src = Path(source) / "_forebay"
    if not src.is_dir():
        return None
    dst = into / Path(os.path.abspath(source)).relative_to("/") / "_forebay"
    with _exclusive(dst):
        if not dst.exists():
            shutil.copytree(src, dst, symlinks=True)
    return dst


# ------------------------------------------------------------------------------------------- compare


def _close(a: dict[str, Any], b: dict[str, Any], rtol: float, atol: float) -> bool:
    if a.get("nonfinite") != b.get("nonfinite"):
        return False
    for k in ("mean", "std", "min", "max", "absmean"):
        if k in a or k in b:
            x, y = a.get(k), b.get(k)
            if x is None or y is None or abs(x - y) > atol + rtol * max(abs(x), abs(y)):
                return False
    return True


def compare_case(old: list[dict[str, Any]], new: list[dict[str, Any]], rtol: float,
                 atol: float) -> list[str]:
    """The differences between two captures of one case, first ones first (empty when they agree)."""
    out: list[str] = []
    ho, hn = old[0]["header"], new[0]["header"]
    if ho["epoch_bounds"] != hn["epoch_bounds"]:
        out.append(f"epoch bounds {ho['epoch_bounds']} -> {hn['epoch_bounds']}")
    so = [ln for ln in old if "phase" in ln]
    sn = [ln for ln in new if "phase" in ln]
    if [(ln["phase"], ln["step"]) for ln in so] != [(ln["phase"], ln["step"]) for ln in sn]:
        out.append(f"steps {[(ln['phase'], ln['step']) for ln in so][:6]} -> "
                   f"{[(ln['phase'], ln['step']) for ln in sn][:6]}")
    for a, b in zip(so, sn):
        where = f"{a['phase']} step {a['step']}"
        ea, eb = a["entries"], b["entries"]
        if ea.keys() != eb.keys():
            out.append(f"{where}: entries {sorted(set(ea) ^ set(eb))} differ")
        for k in sorted(set(ea) & set(eb)):
            x, y = ea[k], eb[k]
            for f in ("kind", "dtype", "shape"):
                if x.get(f) != y.get(f):
                    out.append(f"{where}: {k} {f} {x.get(f)} -> {y.get(f)}")
            if x["exact"]:
                if x["digest"] != y["digest"]:
                    out.append(f"{where}: {k} differs" + (f" ({_first_diff(x['values'], y.get('values'))})"
                                                          if "values" in x else ""))
            elif x["digest"] != y["digest"] and not _close(x.get("stats", {}), y.get("stats", {}), rtol, atol):
                out.append(f"{where}: {k} statistics {x.get('stats')} -> {y.get('stats')}")
    fo, fn = old[-1].get("footer", {}), new[-1].get("footer", {})
    for k in ("resume", "preview_agrees"):
        if fo.get(k) != fn.get(k):
            out.append(f"footer {k}: {fo.get(k)} -> {fn.get(k)}")
    return out


def _first_diff(a: Any, b: Any) -> str:
    fa, fb = np.asarray(a).ravel(), np.asarray(b if b is not None else []).ravel()
    for i in range(min(len(fa), len(fb))):
        if fa[i] != fb[i]:
            return f"first at flat index {i}: {fa[i]} -> {fb[i]}"
    return f"lengths {len(fa)} -> {len(fb)}"


def compare(old: Path, new: Path, rtol: float, atol: float) -> int:
    status = 0
    for p in sorted(old.glob("*.jsonl")):
        q = new / p.name
        if not q.exists():
            print(f"{p.stem:40} MISSING from {new}")
            status = max(status, 2)
            continue
        diffs = compare_case(read_case(p), read_case(q), rtol, atol)
        if diffs:
            status = max(status, 1) if status != 2 else 2
            print(f"{p.stem:40} DIFFERS: {len(diffs)} differences; first: {diffs[0]}")
            for d in diffs[1:4]:
                print(" " * 42 + d)
        else:
            print(f"{p.stem:40} same")
    if (old / "digest.json").exists() and (new / "digest.json").exists():
        do, dn = (json.loads((d / "digest.json").read_text()) for d in (old, new))
        print(f"schedule digest {do['schedule']} -> {dn['schedule']}; fixture digest {do['fixture']} -> "
              f"{dn['fixture']}")
    return status


# ------------------------------------------------------------------------------------------- driver


def selected(patterns: Sequence[str] | None, group: str | None = None) -> list[str]:
    names = [n for n in CASES if group is None or CASES[n].group.value == group]
    if not patterns:
        return names
    return [n for n in names if any(fnmatch.fnmatchcase(n, p) for p in patterns)]


def _missing(name: str, paths: Paths) -> list[str]:
    case = CASES[name]
    if case.group is Group.ZOO:
        entry = name.removeprefix("zoo-")
        args = _zoo_args(entry, paths.zoo)
        return [args[i] for i in ZOO_NEEDS[entry] if not os.path.exists(args[i])]
    return [str(p) for p in case.needs if not p.exists()]


def _capture_one(name: str, a: argparse.Namespace, paths: Paths) -> tuple[str, dict[str, Any], bool]:
    """Capture case `name` in its own process: (the line to print, the log entry, whether it failed)."""
    missing = _missing(name, paths)
    if missing:
        return f"{name:40} skipped: no {', '.join(missing)}", {"case": name, "skipped": missing}, False
    cmd = [sys.executable, str(HERE), "one", name, "--out", str(a.out / f"{name}.jsonl"), *_path_args(a)]
    if a.steps is not None:
        cmd += ["--steps", str(a.steps)]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(Path.home()), timeout=a.timeout, check=False)
    dt = time.time() - t0
    if r.returncode != 0 and "no forebay manifest" in r.stderr:
        # (data present, its index in a format this build does not read: index it again)
        why = r.stderr.strip().splitlines()[-1]
        return f"{name:40} skipped: {why}", {"case": name, "skipped": why}, False
    if r.returncode != 0:
        return (f"{name:40} FAILED ({dt:.0f} s): {r.stderr.strip().splitlines()[-1:] or ''}",
                {"case": name, "failed": r.stderr[-4000:]}, True)
    lines = read_case(a.out / f"{name}.jsonl")
    foot = lines[-1]["footer"]
    if a.manifests is not None:
        src = lines[0]["header"]["data"]["source"]
        if src and not str(src).startswith(("s3:", "gs:", "az:", "http")):
            keep_manifest(src, a.manifests)
    line = (f"{name:40} {sum('phase' in ln for ln in lines):3d} steps ({dt:.0f} s)  resume "
            f"{foot.get('resume', {}).get('agrees')}  preview {foot.get('preview_agrees')}")
    return line, {"case": name, "s": round(dt, 1), "footer": foot}, False


def capture(a: argparse.Namespace) -> int:
    """Capture the selected cases, `--jobs` at a time (longest first by an earlier capture's times, `--durations`).

    Each case runs in a process of its own, so cases are independent and their order does not matter. With several
    jobs a case that fails is run again alone, as it may have failed only for want of GPU memory beside the others."""
    a.out.mkdir(parents=True, exist_ok=True)
    paths = _paths(a)
    names = selected(a.cases)
    if a.durations is not None:
        # (longest first, so the slowest case does not start last and run alone)
        took = {e["case"]: e["s"] for e in map(json.loads, (a.durations / "capture.log").open()) if "s" in e}
        names = sorted(names, key=lambda n: -took.get(n, 0.0))
    failed: list[str] = []
    with (a.out / "capture.log").open("a") as log:
        def record(result: tuple[str, dict[str, Any], bool], retry: bool) -> None:
            line, entry, bad = result
            if bad and retry:
                failed.append(entry["case"])
                return
            print(line, flush=True)
            log.write(json.dumps(entry) + "\n")
            if bad:
                failed.append(entry["case"])

        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            futures = [pool.submit(_capture_one, n, a, paths) for n in names]
            for fut in as_completed(futures):
                record(fut.result(), retry=a.jobs > 1)
        if a.jobs > 1:
            again, failed[:] = list(failed), []
            for n in again:
                print(f"{n:40} running again alone", flush=True)
                record(_capture_one(n, a, paths), retry=False)
    d = digest_dir(a.out)
    print(f"{len(d['cases'])} cases; schedule digest {d['schedule']}, fixture digest {d['fixture']}")
    return 1 if failed else 0


def one(a: argparse.Namespace) -> int:
    paths = _paths(a)
    tmp = a.out.with_suffix(".partial")
    with tmp.open("w") as f:
        for ln in capture_case(a.case, paths, a.steps):
            f.write(json.dumps(ln) + "\n")
    tmp.replace(a.out)
    return 0


def _paths(a: argparse.Namespace) -> Paths:
    return Paths(data=a.data, tokens=a.tokens, tokens_small=a.tokens_small, fixtures=a.fixtures, zoo=a.zoo)


def _path_args(a: argparse.Namespace) -> list[str]:
    return ["--data", str(a.data), "--tokens", str(a.tokens), "--tokens-small", str(a.tokens_small),
            "--fixtures", str(a.fixtures), "--zoo", str(a.zoo)]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = Paths()

    def paths(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data", type=Path, default=d.data, help="the gate data (paired.py data)")
        p.add_argument("--tokens", type=Path, default=d.tokens)
        p.add_argument("--tokens-small", type=Path, default=d.tokens_small)
        p.add_argument("--fixtures", type=Path, default=d.fixtures, help="the conformance and probe datasets")
        p.add_argument("--zoo", type=Path, default=d.zoo, help="the zoo's data root")
        p.add_argument("--steps", type=int, help="steps per epoch (default: each case's own)")

    ls = sub.add_parser("list")
    ls.add_argument("--group", choices=[g.value for g in Group])
    c = sub.add_parser("capture")
    paths(c)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--cases", nargs="+", help="case names or shell patterns (default: every case)")
    c.add_argument("--manifests", type=Path, help="keep a copy of each local dataset's manifest directory here")
    c.add_argument("--timeout", type=int, default=1800, help="seconds per case")
    c.add_argument("--jobs", type=int, default=1, help="cases captured at once (each in its own process)")
    c.add_argument("--durations", type=Path,
                   help="an earlier capture whose case times order this one (longest first; for --jobs)")
    o = sub.add_parser("one")
    paths(o)
    o.add_argument("case", choices=list(CASES))
    o.add_argument("--out", type=Path, required=True)
    cp = sub.add_parser("compare")
    cp.add_argument("old", type=Path)
    cp.add_argument("new", type=Path)
    cp.add_argument("--rtol", type=float, default=0.01)
    cp.add_argument("--atol", type=float, default=0.5)
    dg = sub.add_parser("digest")
    dg.add_argument("dir", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for n in selected(None, a.group):
            print(n)
        return 0
    if a.cmd == "capture":
        return capture(a)
    if a.cmd == "one":
        return one(a)
    if a.cmd == "compare":
        return compare(a.old, a.new, a.rtol, a.atol)
    print(json.dumps(digest_dir(a.dir), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
