"""Machine tuning: the IO knobs whose best values depend on the machine (cores, L3 size, DRAM and
PCIe bandwidth, NIC, store latency) are runtime settings, never compiled in.

    t = fb.Tuning(io_threads=4, local_staged_mb=8)          # by hand
    rep = fb.tune(pipe)                                      # measured on this machine, on this pipeline
    print(rep.text()); rep.tuning.save("~/.config/forebay/tuning-gpu0.json")
    pipe = pipe.to_torch("cuda:0", tuning=fb.Tuning.load("~/.config/forebay/tuning-gpu0.json"))

A field left None keeps the lane's default. Files are read only when you load them (no
environment variables, no implicit config). Pipeline.explain() shows the tuning in effect.

Knobs: io_threads (IO runtime workers per lane: page-cache copies and transfers run on them),
part_mb (reads above this split into parallel parts), chunk_mb (tensor streaming chunk),
local_staged_mb / remote_staged_mb (tensor lane bytes in flight: small for local files so staged
chunks stay in L3, latency x bandwidth for remote stores), local_window / remote_window (chunks
in flight per streamed read), inline_first (sequential readers), max_inflight_mb,
steps_in_flight (python stage: steps read at once), decoded_pool_mb (audio / patches: host decoded
pool), gpu_pool_mb (video / images: GPU decoded pool), threads / lookahead / max_batches_out / io_limit (to_torch's knobs; override the pipeline's
when set).
"""
from __future__ import annotations

import gc
import json
import os
import statistics
import time
from dataclasses import asdict, dataclass, field, fields, replace

_MB = 1 << 20


@dataclass(frozen=True)
class Tuning:
    io_threads: int | None = None
    part_mb: float | None = None
    chunk_mb: float | None = None
    local_staged_mb: float | None = None
    remote_staged_mb: float | None = None
    local_window: int | None = None
    remote_window: int | None = None
    inline_first: bool | None = None
    max_inflight_mb: float | None = None
    #: Python stage: steps whose reads run at once (default 2; 1 = one step after another).
    steps_in_flight: int | None = None
    #: Image lane: pinned staging regions, i.e. batches between IO and upload at once (default 6;
    #: 3 left the baked-ImageNet lane at 15k img/s, 8 reached 22k).
    staging_buffers: int | None = None
    #: Video lane (hybrid): nice of the CPU decode workers vs the NVDEC sessions (default 5).
    cpu_decode_nice: int | None = None
    #: Video lane (decode "cpu" / "hybrid"): CPU decode workers (overrides .video(cpu_threads=)).
    cpu_decoders: int | None = None
    #: Video lane (hybrid): VRAM (MiB) for output batches CPU workers decode ahead into (default 1024).
    hybrid_extra_mb: int | None = None
    #: Audio / patches lanes: host decoded pool (MiB; default 0, off): a row's decoded samples
    #: (audio) or a volume's decompressed chunks (patches, CPU decompression) kept so later uses
    #: skip the decode. Outputs never depend on it; plan_view() models its hits (pool_hit).
    decoded_pool_mb: int | None = None
    #: Video (and images with a window plan) lanes: GPU decoded pool (MiB of VRAM; default 0, off).
    #: Video: a clip's shown frames at full resolution serve later uses of the same frames of the
    #: same video (keyframe-aligned clips of oversampled videos repeat; random starts do not);
    #: images: Window(gpu_pool_mb), which this overrides. plan_view(resolve=True) models its hits.
    gpu_pool_mb: int | None = None
    #: The loader's own knobs (to_torch's): decode / worker threads, batches read ahead, finished
    #: batches held, IO concurrency. Set here they override the pipeline's values, so one saved
    #: Tuning is a whole machine profile.
    threads: int | None = None
    lookahead: int | None = None
    max_batches_out: int | None = None
    io_limit: int | None = None

    def pipeline_overrides(self) -> dict:
        """The Pipeline fields this tuning sets (to_torch's knobs)."""
        m = {"threads": "_threads", "lookahead": "_lookahead", "max_batches_out": "_max_batches_out",
             "io_limit": "_io_limit"}
        return {m[k]: v for k, v in self.set().items() if k in m}

    def lane_kw(self, lane: str) -> dict:
        """Lane arguments outside the IO tuning dict (decoded_pool_mb: audio / patches;
        gpu_pool_mb: video / images)."""
        if lane in ("audio", "patches") and self.decoded_pool_mb is not None:
            return {"decoded_pool_mb": int(self.decoded_pool_mb)}
        if lane in ("video", "image") and self.gpu_pool_mb is not None:
            return {"gpu_pool_mb": int(self.gpu_pool_mb)}
        return {}

    def as_kw(self) -> dict:
        """The lanes' `tuning` argument (bytes; None keys omitted)."""
        b = lambda v: None if v is None else int(v * _MB)  # noqa: E731
        kw = dict(io_threads=self.io_threads, part_size=b(self.part_mb), chunk=b(self.chunk_mb),
                  local_staged=b(self.local_staged_mb), remote_staged=b(self.remote_staged_mb),
                  local_window=self.local_window, remote_window=self.remote_window, inline_first=self.inline_first,
                  max_inflight_bytes=b(self.max_inflight_mb), staging_buffers=self.staging_buffers,
                  cpu_decode_nice=self.cpu_decode_nice, hybrid_extra_mb=self.hybrid_extra_mb)
        return {k: v for k, v in kw.items() if v is not None}

    def set(self) -> dict:
        """The fields set (not None)."""
        return {k: v for k, v in asdict(self).items() if v is not None}

    def save(self, path: str, note: str | None = None) -> str:
        path = os.path.expanduser(path)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"tuning": self.set(), "note": note}, f, indent=1)
        return path

    @staticmethod
    def load(path: str) -> "Tuning":
        with open(os.path.expanduser(path)) as f:
            d = json.load(f)
        d = d.get("tuning", d)
        names = {f.name for f in fields(Tuning)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"{path}: unknown tuning keys {sorted(unknown)}")
        return Tuning(**d)

    def __str__(self) -> str:
        s = self.set()
        return "Tuning(" + ", ".join(f"{k}={v}" for k, v in s.items()) + ")" if s else "Tuning(defaults)"


@dataclass
class TuneReport:
    tuning: Tuning
    baseline: float  # samples/s with the starting tuning
    best: float
    unit: str
    trials: list = field(default_factory=list)  # (knob, value, samples/s median, runs, kept)
    gbps: dict = field(default_factory=dict)  # tuning str -> delivered GB/s (device tensors)

    def text(self) -> str:
        lines = [f"tune: {self.baseline:.1f} -> {self.best:.1f} {self.unit} "
                 f"({100 * (self.best / max(self.baseline, 1e-9) - 1):+.0f}%), {self.tuning}"]
        for knob, v, med, runs, kept in self.trials:
            lines.append(f"  {knob}={v}: {med:.1f} {self.unit} ({', '.join(f'{r:.0f}' for r in runs)})"
                         + ("  <- kept" if kept else ""))
        return "\n".join(lines)


def _lanes(pipe) -> set:
    k = set()
    if pipe._python is not None:
        return {"python"}
    if pipe._tensors:
        k.add("tensor")
    if pipe._image is not None:
        k.add("image")
    if pipe._video is not None:
        k.add("video")
    if pipe._audio is not None:
        k.add("audio")
    if pipe._patches is not None:
        k.add("patches")
    return k


def default_grid(pipe) -> dict:
    """The knobs worth sweeping for `pipe`'s lanes and source, in sweep order."""
    lanes = _lanes(pipe)
    uri = pipe.plan.source.uri
    remote = "://" in uri and not uri.startswith("file://")
    g = {}
    if "tensor" in lanes:
        if remote:
            g["remote_staged_mb"] = [32, 64, 128, 256]
            g["remote_window"] = [4, 8, 16]
        else:
            g["local_staged_mb"] = [4, 8, 16, 32]
            g["local_window"] = [1, 2, 4]
    if "python" in lanes:
        g["steps_in_flight"] = [1, 2, 3, 4]
    if lanes & {"image", "python", "patches"}:
        g["threads"] = [4, 6, 8, 12, 16]
    if "image" in lanes:
        g["staging_buffers"] = [2, 3, 4, 6, 8]
    if "video" in lanes and pipe._video.decode != "nvdec":
        n = os.cpu_count() or 8
        g["cpu_decoders"] = sorted({max(1, n // 4), max(1, n // 2), max(1, 2 * n // 3), max(1, 5 * n // 6)})
        # Hybrid: CPU workers decode further ahead with more look-ahead and output batches (baked
        # whole videos: look-ahead 64 +7%, plus a 2 GiB budget +15% for 1 GB more VRAM).
        # (Video look-ahead counts batches, at least 16 and 32 items in hybrid.)
        g["lookahead"] = [16, 32, 64, 128]
        g["hybrid_extra_mb"] = [512, 1024, 2048]
    g.setdefault("lookahead", [2, 4, 8])
    g["io_threads"] = [1, 2, 4, 6, 8]
    g["part_mb"] = [1, 2, 8, 32]
    return g


def _nbytes(b) -> int:
    import torch

    if torch.is_tensor(b):
        return b.numel() * b.element_size() if b.is_cuda else 0
    if isinstance(b, dict):
        return sum(_nbytes(v) for v in b.values())
    if isinstance(b, (list, tuple)):
        return sum(_nbytes(v) for v in b)
    return 0


def measure(pipe, tuning: Tuning | None, batches: int = 100, warmup: int = 10, min_seconds: float = 3.0) -> tuple:
    """(samples/s, delivered GB/s) of `pipe` with `tuning`, after `warmup` batches, over at least
    `batches` batches and `min_seconds` (short windows are noise: 60 whole videos took < 1 s and the
    same setting measured 966 and 2,036 /s)."""
    import torch

    p = replace(pipe, _tuning=tuning, **(tuning.pipeline_overrides() if tuning else {}))
    t0, n, nb = None, 0, 0
    it = iter(p)
    try:
        for i, (_, b) in enumerate(it):
            if i == warmup:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                t0, n, nb = time.perf_counter(), 0, 0
            n += pipe.plan.local_batch
            nb += _nbytes(b)
            if i >= warmup + batches - 1 and time.perf_counter() - t0 >= min_seconds:
                break
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    finally:
        # Close the iterator before collecting: an open generator keeps the trial's lanes (decoder
        # sessions, pinned and device memory) alive into the next trial.
        it.close()
        del it, p
        b = None
        gc.collect()
        if torch.cuda.is_available():
            # The trial's batches sit in torch's caching allocator; the next trial's lanes allocate
            # through the driver and cannot reuse that cache (8 GB GPUs ran out of memory).
            torch.cuda.empty_cache()
    return n / dt, nb / dt / 1e9


def _out_of_memory(e: BaseException) -> bool:
    return "OUT_OF_MEMORY" in str(e) or "out of memory" in str(e)


def tune(pipe, grid: dict | None = None, start: Tuning | None = None, batches: int = 100, warmup: int = 10,
         repeats: int = 2, min_gain: float = 0.03, min_seconds: float = 3.0) -> TuneReport:
    """Measure this machine's best IO knobs on `pipe` (one knob at a time, `repeats` runs per value,
    median; a value replaces the current one only if it is `min_gain` faster). Data that the real
    run reads warm (page cache) should be warm here too. Returns a TuneReport (.tuning to save)."""
    grid = grid or default_grid(pipe)
    cur = start or (pipe._tuning if pipe._tuning is not None else Tuning())

    def med(t):
        runs = [measure(pipe, t, batches, warmup, min_seconds) for _ in range(repeats)]
        return statistics.median(r[0] for r in runs), [r[0] for r in runs], statistics.median(r[1] for r in runs)

    base, _, gb = med(cur)
    rep = TuneReport(cur, base, base, "samples/s", gbps={str(cur): gb})
    best = base
    for knob, values in grid.items():
        for v in values:
            if getattr(cur, knob) == v:
                continue
            t = replace(cur, **{knob: v})
            try:
                m, runs, gb = med(t)
            except RuntimeError as e:  # a value this GPU cannot hold is not a candidate
                if not _out_of_memory(e):
                    raise
                gc.collect()
                rep.trials.append((knob, v, 0.0, [], False))
                continue
            rep.gbps[str(t)] = gb
            kept = m > best * (1 + min_gain)
            rep.trials.append((knob, v, m, runs, kept))
            if kept:
                cur, best = t, m
    rep.tuning, rep.best = cur, best
    return rep
