"""Machine tuning: runtime settings, never compiled in.

The IO knobs whose best values depend on the machine (cores, L3 size, DRAM and PCIe bandwidth, NIC,
store latency) are settings of `Tuning`.

    t = forebay.Tuning(io_threads=4, local_staged_mb=8)          # by hand
    rep = forebay.tune(pipe)                                      # measured on this machine, on this pipeline
    print(rep.text()); rep.tuning.save("~/.config/forebay/tuning-gpu0.json")
    pipe = pipe.to_torch("cuda:0", tuning=forebay.Tuning.load("~/.config/forebay/tuning-gpu0.json"))

A field left None keeps the lane's default. Files are read only when you load them (no
environment variables, no implicit config). Pipeline.explain() shows the tuning in effect.

Knobs: io_threads (IO runtime workers per lane: page-cache copies and transfers run on them),
part_mb (reads above this split into parallel parts), chunk_mb (tensor streaming chunk),
local_staged_mb / remote_staged_mb (tensor lane bytes in flight: small for local files so staged
chunks stay in L3, latency x bandwidth for remote stores), local_window / remote_window (chunks
in flight per streamed read), inline_first (sequential readers), max_inflight_mb,
steps_in_flight (python stage: steps read at once), decoded_pool_mb (audio / patches: host decoded
pool), gpu_pool_mb (video / images: GPU decoded pool), threads / lookahead / max_batches_out / io_limit (to_torch's knobs; override the pipeline's
when set), stage_threads (the built-in stages' worker threads on the CPU).
"""
from __future__ import annotations

import gc
import json
import os
import statistics
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any

from forebay.host import available_ram_bytes, cores, rss_bytes as _rss_bytes  # noqa: F401 (re-exported)
from forebay.options import Jpeg, VideoDecode

if TYPE_CHECKING:
    from forebay import Pipeline
    from forebay.arrays import Library

_MB = 1 << 20


@dataclass(frozen=True)
class Tuning:
    """Machine-dependent IO and loader knobs, set at run time and never compiled in.

    The best values depend on the machine (cores, L3 size, DRAM and PCIe bandwidth, NIC, store
    latency). Every field defaults to `None`, which keeps the lane's own default. Measure a machine's
    values with [`forebay.tune`][forebay.tune], save them with `save`, and pass the loaded tuning to
    `Pipeline.to_torch(tuning=)`. Files are read only when you call `load` (no environment
    variables, no implicit config). `Pipeline.explain()` shows the tuning in effect.

    ```python
    t = forebay.Tuning(io_threads=4, local_staged_mb=8)           # by hand
    rep = forebay.tune(pipe)                                      # measured on this machine and pipeline
    rep.tuning.save("~/.config/forebay/tuning-gpu0.json")
    pipe = pipe.to_torch("cuda:0", tuning=forebay.Tuning.load("~/.config/forebay/tuning-gpu0.json"))
    ```

    Args:
        io_threads: Worker threads of the lane's IO runtime (page-cache copies and transfers run on
            them). Raise it when IO is the binding stage and cores are free.
        part_mb: Reads larger than this (MiB; scheduler default 8) are split into parallel parts. Smaller parts spread one
            large read over more connections or threads; larger ones cut request overhead.
        chunk_mb: Tensor lane streaming chunk (MiB; lane default 1).
        local_staged_mb: Tensor lane, local files: MiB of tensor bytes staged in flight (lane default
            8). Keep it small so staged chunks stay in L3 between the read that fills them and the
            copy that drains them.
        remote_staged_mb: Tensor lane, remote stores: MiB staged in flight (lane default 64). Size it
            to latency x bandwidth of the store.
        local_window: Tensor lane, local files: chunks in flight per streamed read (default 2).
        remote_window: Tensor lane, remote stores: chunks in flight per streamed read (default 8).
        inline_first: Poll single-part reads once on the caller's task first (default off). Helps
            sequential readers on page-cache hits; hurts callers that issue many reads from one task.
        max_inflight_mb: Cap on MiB requested but not yet received (scheduler default 512). About
            target bandwidth x round-trip time.
        steps_in_flight: Python stage: steps whose reads run at once (default 2; 1 = one step after
            another).
        staging_buffers: Image lane: pinned staging regions, i.e. batches between IO and upload at
            once (default 6; 3 left the baked-ImageNet lane at 15k img/s, 8 reached 22k).
        decode_chunk: Image lane: decode jobs a decode thread takes per pull from the shared queue
            (default 1). One lock per chunk instead of per image cuts contention at high thread
            counts, at the cost of a few items of tail per batch.
        hw_jpeg_batch: Image lane with `jpeg=forebay.Jpeg.HARDWARE`: images per batched nvJPEG call
            (default 64; short chunks are padded to it).
        hw_jpeg_workers: Image lane with `jpeg=forebay.Jpeg.HARDWARE`: batched nvJPEG workers (default 4).
        read_arena_mb: Image lane: read arena in MiB (default: local item reads use 2 x the bytes of
            the batches in flight, 32 to 256 MiB; remote reads, clips and window plans 256 MiB).
        cpu_decode_nice: Video lane (hybrid): nice value of the CPU decode workers relative to the
            NVDEC sessions (default 5). The sessions need a little CPU (parsing, feeding) to keep
            the decoder busy and lose it to a full set of CPU decoders otherwise. 0 = same priority.
        cpu_decoders: Video lane (`decode=forebay.VideoDecode.CPU` or `HYBRID`): CPU decode workers.
            Overrides `.video(cpu_threads=)`.
        hybrid_extra_mb: Video lane (hybrid): VRAM in MiB for the output batches CPU workers decode
            ahead into (default 1024).
        decoded_pool_mb: Audio and patches lanes: host decoded pool in MiB (default 0, off). Keeps a
            row's decoded samples (audio) or a volume's decompressed chunks (patches, CPU
            decompression) so later uses skip the decode. Outputs never depend on it;
            `plan_view()` models its hits (`pool_hit`).
        gpu_pool_mb: Video, and images with a window plan: GPU decoded pool in MiB of VRAM (default 0,
            off). Video: a clip's shown frames at full resolution serve later uses of the same
            frames of the same video (keyframe-aligned clips of oversampled videos repeat; random
            starts do not). Images: overrides `Window(gpu_pool_mb)`. `plan_view(resolve=True)` models
            its hits.
        threads: The loader's decode / worker threads (`to_torch`'s `threads`). Set here, it overrides
            the pipeline's value, so one saved Tuning is a whole machine profile.
        lookahead: Batches read ahead (`to_torch`'s `lookahead`); overrides the pipeline's value.
        max_batches_out: Finished batches held (`to_torch`'s `max_batches_out`); overrides the
            pipeline's value.
        io_limit: IO concurrency (`to_torch`'s `io_limit`); overrides the pipeline's value.
        stage_threads: Worker threads of the built-in stages (`.augment`, `.geometric`, `.mixup`,
            `.mosaic`, `.heatmaps`) on a CPU pipeline (default: all cores). The pipeline owns a
            pool of this many threads; the lanes' decode threads (`threads`) run beside it. GPU
            pipelines do not use it.
    """

    io_threads: int | None = None
    part_mb: float | None = None
    chunk_mb: float | None = None
    local_staged_mb: float | None = None
    remote_staged_mb: float | None = None
    local_window: int | None = None
    remote_window: int | None = None
    inline_first: bool | None = None
    max_inflight_mb: float | None = None
    steps_in_flight: int | None = None
    staging_buffers: int | None = None
    decode_chunk: int | None = None
    hw_jpeg_batch: int | None = None
    hw_jpeg_workers: int | None = None
    read_arena_mb: float | None = None
    cpu_decode_nice: int | None = None
    cpu_decoders: int | None = None
    hybrid_extra_mb: int | None = None
    decoded_pool_mb: int | None = None
    gpu_pool_mb: int | None = None
    threads: int | None = None
    lookahead: int | None = None
    max_batches_out: int | None = None
    io_limit: int | None = None
    stage_threads: int | None = None

    def pipeline_overrides(self) -> dict[str, Any]:
        """Return the `Pipeline` fields this tuning sets (`to_torch`'s knobs).

        Returns:
            Private field name (`_threads`, `_lookahead`, `_max_batches_out`, `_io_limit`) to value,
            for the loader knobs that are set.
        """
        m = {"threads": "_threads", "lookahead": "_lookahead", "max_batches_out": "_max_batches_out",
             "io_limit": "_io_limit"}
        return {m[k]: v for k, v in self.set().items() if k in m}

    def lane_kw(self, lane: str) -> dict[str, int]:
        """Return the lane arguments that live outside the IO tuning dict.

        These are `decoded_pool_mb` (audio and patches lanes) and `gpu_pool_mb` (video and image
        lanes).

        Args:
            lane: Lane name: `"audio"`, `"patches"`, `"video"` or `"image"`; other lanes get none.

        Returns:
            `{"decoded_pool_mb": int}` or `{"gpu_pool_mb": int}` when set for `lane`, else empty.
        """
        if lane in ("audio", "patches") and self.decoded_pool_mb is not None:
            return {"decoded_pool_mb": int(self.decoded_pool_mb)}
        if lane in ("video", "image") and self.gpu_pool_mb is not None:
            return {"gpu_pool_mb": int(self.gpu_pool_mb)}
        return {}

    def as_kw(self) -> dict[str, int | bool]:
        """Return the lanes' `tuning` argument.

        Returns:
            The IO knobs under the lane keyword names, with sizes converted from MiB to bytes. Knobs
            left `None` are omitted.
        """
        def b(v: float | None) -> int | None:
            return None if v is None else int(v * _MB)

        kw = dict(io_threads=self.io_threads, part_size=b(self.part_mb), chunk=b(self.chunk_mb),
                  local_staged=b(self.local_staged_mb), remote_staged=b(self.remote_staged_mb),
                  local_window=self.local_window, remote_window=self.remote_window, inline_first=self.inline_first,
                  max_inflight_bytes=b(self.max_inflight_mb), staging_buffers=self.staging_buffers,
                  decode_chunk=self.decode_chunk, hw_jpeg_batch=self.hw_jpeg_batch,
                  hw_jpeg_workers=self.hw_jpeg_workers,
                  read_arena=b(self.read_arena_mb),
                  cpu_decode_nice=self.cpu_decode_nice, hybrid_extra_mb=self.hybrid_extra_mb)
        return {k: v for k, v in kw.items() if v is not None}

    def set(self) -> dict[str, Any]:
        """Return the fields that are set.

        Returns:
            Field name to value, for every field that is not `None`.
        """
        return {k: v for k, v in asdict(self).items() if v is not None}

    def save(self, path: str, note: str | None = None) -> str:
        """Write the set fields to a JSON file, creating its directory.

        Args:
            path: Destination; `~` is expanded.
            note: Free text stored beside the tuning (for example the machine and pipeline it was
                measured on).

        Returns:
            The expanded path written.
        """
        path = os.path.expanduser(path)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"tuning": self.set(), "note": note}, f, indent=1)
        return path

    @staticmethod
    def load(path: str) -> "Tuning":
        """Read a tuning saved by `save`.

        Args:
            path: JSON file; `~` is expanded. A bare dict of fields is accepted too.

        Returns:
            The loaded `Tuning`.

        Raises:
            ValueError: The file has keys that are not `Tuning` fields.
        """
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


@dataclass(frozen=True)
class Trial:
    """One knob value that `forebay.tune` measured.

    Args:
        knob: The `Tuning` field varied.
        value: The value tried.
        rate: Median rate over the runs (samples/s).
        runs: The rate of each run.
        kept: Whether the value became the current tuning (it beat the best by `min_gain`).
        ram_gb: Host RAM the trial added at peak, in GB, over the moment it started.
        rejected: Why the value was not a candidate ("over the RAM budget", "out of GPU memory");
            `None` when it was measured.
    """
    knob: str
    value: object
    rate: float
    runs: tuple[float, ...]
    kept: bool
    ram_gb: float
    rejected: str | None = None


@dataclass
class TuneReport:
    """The result of `forebay.tune`: the best tuning found and every trial behind it.

    Args:
        tuning: The best `Tuning` found; save it with `Tuning.save`.
        baseline: Samples/s with the starting tuning.
        best: Samples/s with `tuning`.
        unit: Unit of the rates (`"samples/s"`).
        trials: One `Trial` per knob value measured or rejected.
        gbps: Delivered GB/s of device tensors, keyed by the string of each tuning measured.
        ram_budget_gb: Host RAM in GB a trial may add (`forebay.tune(ram_budget_gb=)`).
    """
    tuning: Tuning
    baseline: float
    best: float
    unit: str
    trials: list[Trial] = field(default_factory=list)
    gbps: dict[str, float] = field(default_factory=dict)
    ram_budget_gb: float = 0.0

    def text(self) -> str:
        """Return the report as text: the change in rate, the tuning, and one line per trial."""
        lines = [f"tune: {self.baseline:.1f} -> {self.best:.1f} {self.unit} "
                 f"({100 * (self.best / max(self.baseline, 1e-9) - 1):+.0f}%), {self.tuning} "
                 f"(RAM budget {self.ram_budget_gb:.1f} GB per trial)"]
        for t in self.trials:
            if t.rejected:
                lines.append(f"  {t.knob}={t.value}: {t.rejected}")
                continue
            lines.append(f"  {t.knob}={t.value}: {t.rate:.1f} {self.unit} ({', '.join(f'{r:.0f}' for r in t.runs)}), "
                         f"+{t.ram_gb:.2f} GB RAM" + ("  <- kept" if t.kept else ""))
        return "\n".join(lines)


def _lanes(pipe: "Pipeline") -> set[str]:
    k: set[str] = set()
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


def default_grid(pipe: "Pipeline") -> dict[str, list[int]]:
    """Return the knobs worth sweeping for `pipe`'s lanes and source, in sweep order.

    Args:
        pipe: The pipeline to tune.

    Returns:
        `Tuning` field name to the ascending values to try. Remote sources get remote knobs
        (`remote_staged_mb`, `remote_window`, `io_limit`), local ones local knobs.
    """
    lanes = _lanes(pipe)
    uri = pipe.plan.source.uri
    remote = "://" in uri and not uri.startswith("file://")
    g: dict[str, list[int]] = {}
    if "tensor" in lanes:
        if remote:
            g["remote_staged_mb"] = [32, 64, 128, 256]
            g["remote_window"] = [4, 8, 16]
        else:
            g["local_staged_mb"] = [4, 8, 16, 32]
            g["local_window"] = [1, 2, 4]
    if "python" in lanes:
        g["steps_in_flight"] = [1, 2, 3, 4]
    if lanes & {"image", "python", "patches", "audio"}:
        c = cores()                 # (A100 box: as-is peaked at 3/4 of the cores, a bake at all of them)
        g["threads"] = sorted({max(2, c // 2), max(2, 3 * c // 4), c, 3 * c // 2})
    if "image" in lanes:
        g["staging_buffers"] = [2, 3, 4, 6, 8]
        g["decode_chunk"] = [1, 4, 8, 16]
        assert pipe._image is not None  # (the "image" lane)
        if pipe._image.jpeg == Jpeg.HARDWARE:
            g["hw_jpeg_batch"] = [16, 32, 64, 128]
            g["hw_jpeg_workers"] = [1, 2, 3, 4]
    if "video" in lanes and pipe._video is not None and pipe._video.decode != VideoDecode.NVDEC:
        n = cores()
        g["cpu_decoders"] = sorted({max(1, n // 4), max(1, n // 2), max(1, 2 * n // 3), max(1, 5 * n // 6)})
        # Hybrid: CPU workers decode further ahead with more look-ahead and output batches (baked
        # whole videos: look-ahead 64 +7%, plus a 2 GiB budget +15% for 1 GB more VRAM).
        # (Video look-ahead counts batches, at least 16 and 32 items in hybrid.)
        g["lookahead"] = [16, 32, 64, 128]
        if pipe._device is not None:  # (a CPU pipeline has no hybrid output batches)
            g["hybrid_extra_mb"] = [512, 1024, 2048]
    # Remote stores are latency-bound: requests in flight (io_limit, the scheduler's starting
    # concurrency) and batches read ahead are the levers (S3 + 20 ms: images at 1 GET each kept
    # 6 decode threads 26% busy at the local grid's values).
    g.setdefault("lookahead", [4, 8, 16, 32] if remote else [2, 4, 8])
    if remote:
        g["io_limit"] = [16, 32, 64, 128]
    g["io_threads"] = [1, 2, 4, 6, 8]
    g["part_mb"] = [1, 2, 8, 32]
    return g


def _nbytes(b: Any, lib: "Library") -> int:  # (b: a batch, or any value in one)
    """Device bytes of the arrays in batch `b` (lib: the pipeline's forebay.arrays.Library)."""
    if lib.is_array(b):
        return lib.device_nbytes(b)
    if isinstance(b, dict):
        return sum(_nbytes(v, lib) for v in b.values())
    if isinstance(b, (list, tuple)):
        return sum(_nbytes(v, lib) for v in b)
    return 0


class OverBudget(RuntimeError):
    """Raised when a tune trial adds more host RAM than `forebay.tune`'s `ram_budget_gb` (it stops early)."""


class _RamWatch:
    """Watch the peak host RAM a trial adds.

    Process RSS over its start is sampled every 10 ms; `over` is set once it passes `limit` bytes,
    so the trial stops before the machine (or its cgroup) runs out."""

    def __init__(self, limit: int | None) -> None:
        self.limit, self.base, self.peak = limit, _rss_bytes(), 0
        self.over = threading.Event()
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def sample(self) -> None:
        self.peak = max(self.peak, _rss_bytes() - self.base)
        if self.limit is not None and self.peak > self.limit:
            self.over.set()

    def _run(self) -> None:
        while not self._stop.wait(0.01):
            self.sample()

    def stop(self) -> float:
        self._stop.set()
        self._t.join()
        return self.peak / 1e9


def measure(pipe: "Pipeline", tuning: Tuning | None, batches: int = 100, warmup: int = 10, min_seconds: float = 3.0,
            ram_limit: int | None = None, usage: dict[str, float] | None = None) -> tuple[float, float]:
    """Measure `pipe` with `tuning`.

    Short windows are noise: 60 whole videos took under 1 s and the same setting measured 966 and
    2,036 /s.

    Args:
        pipe: The pipeline to run.
        tuning: The tuning to apply (`None`: the pipeline's own).
        batches: Batches to measure over, at least.
        warmup: Batches run before the clock starts.
        min_seconds: Measure for at least this long.
        ram_limit: Host RAM in bytes the run may add; past it the run stops with `OverBudget`.
        usage: If given, `usage["ram_gb"]` is set to the RAM the run added at peak.

    Returns:
        `(samples/s, delivered GB/s)`.

    Raises:
        OverBudget: The run added more than `ram_limit` of host RAM.
    """
    p = replace(pipe, _tuning=tuning, **(tuning.pipeline_overrides() if tuning else {}))
    lib = p._lib
    t0: float | None = None
    n, nb = 0, 0
    watch = _RamWatch(ram_limit)
    it = iter(p)
    try:
        for i, (_, b) in enumerate(it):
            if watch.over.is_set():
                assert ram_limit is not None  # (`over` is only set past a limit)
                raise OverBudget(f"added more than {ram_limit / 1e9:.1f} GB of host RAM")
            if i == warmup:
                lib.synchronize()
                t0, n, nb = time.perf_counter(), 0, 0
            n += pipe.plan.local_batch
            nb += _nbytes(b, lib)
            if i >= warmup + batches - 1 and t0 is not None and time.perf_counter() - t0 >= min_seconds:
                break
        lib.synchronize()
        assert t0 is not None, "fewer batches than the warmup"
        dt = time.perf_counter() - t0
    finally:
        # Close the iterator before collecting: an open generator keeps the trial's lanes (decoder
        # sessions, pinned and device memory) alive into the next trial. (Sampled first: closing
        # frees what the trial held, possibly between the watcher's samples.)
        watch.sample()
        it.close()
        del it, p
        b = None
        gc.collect()
        lib.release_cache()
        ram = watch.stop()
        if usage is not None:
            usage["ram_gb"] = ram
    if ram_limit is not None and ram * 1e9 > ram_limit:  # (a short run can finish between samples)
        raise OverBudget(f"added {ram:.2f} GB of host RAM (budget {ram_limit / 1e9:.1f} GB)")
    return n / dt, nb / dt / 1e9


def _out_of_memory(e: BaseException) -> bool:
    return "OUT_OF_MEMORY" in str(e) or "out of memory" in str(e)


def tune(pipe: "Pipeline", grid: Mapping[str, Sequence[float]] | None = None, start: Tuning | None = None, batches: int = 100, warmup: int = 10,
         repeats: int = 2, min_gain: float = 0.03, min_seconds: float = 3.0,
         ram_budget_gb: float | None = None) -> TuneReport:
    """Measure this machine's best IO knobs on `pipe`.

    Knobs are swept one at a time, `repeats` runs per value, taking the median. A value replaces the
    current one only if it is `min_gain` faster. Data that the real run reads warm (page cache)
    should be warm here too. A trial past the RAM budget stops early and is not a candidate, nor
    are the knob's larger values (grids ascend: deeper look-ahead and bigger windows only hold
    more). Every trial reports the RAM it added in `TuneReport.trials`.

    Args:
        pipe: The pipeline to tune, as it will run.
        grid: `Tuning` field name to the values to try, in sweep order. Default: `default_grid(pipe)`.
        start: The tuning to start from (default: the pipeline's own, else all defaults).
        batches: Batches measured per run, at least.
        warmup: Batches run before the clock starts.
        repeats: Runs per value; the median is used.
        min_gain: Fraction by which a value must beat the best so far to be kept.
        min_seconds: Each run lasts at least this long.
        ram_budget_gb: Host RAM in GB a trial may add. Default: a quarter of the RAM available when
            tuning starts, cgroup limits included.

    Returns:
        A `TuneReport`; its `tuning` is the best found.

    Raises:
        RuntimeError: A trial failed for a reason other than running out of GPU memory.
    """
    grid = grid or default_grid(pipe)
    cur = start or (pipe._tuning if pipe._tuning is not None else Tuning())
    budget = int((ram_budget_gb * 1e9) if ram_budget_gb is not None else available_ram_bytes() / 4)

    def med(t: Tuning) -> tuple[float, list[float], float, float]:
        runs: list[tuple[float, float]] = []
        ram = 0.0
        for _ in range(repeats):
            u: dict[str, float] = {}
            runs.append(measure(pipe, t, batches, warmup, min_seconds, ram_limit=budget, usage=u))
            ram = max(ram, u["ram_gb"])
        return statistics.median(r[0] for r in runs), [r[0] for r in runs], statistics.median(r[1] for r in runs), ram

    base, _, gb, _ = med(cur)
    rep = TuneReport(cur, base, base, "samples/s", gbps={str(cur): gb}, ram_budget_gb=budget / 1e9)
    best = base
    for knob, values in grid.items():
        for v in values:
            if getattr(cur, knob) == v:
                continue
            knob_kw: dict[str, Any] = {knob: v}  # (Any: the knob is chosen by name at run time)
            t = replace(cur, **knob_kw)
            try:
                m, runs, gb, ram = med(t)
            except OverBudget as e:
                gc.collect()
                rep.trials.append(Trial(knob, v, 0.0, (), False, budget / 1e9, f"stopped: {e}"))
                break  # (larger values of this knob hold more)
            except RuntimeError as e:  # a value this GPU cannot hold is not a candidate
                if not _out_of_memory(e):
                    raise
                gc.collect()
                rep.trials.append(Trial(knob, v, 0.0, (), False, 0.0, "out of GPU memory"))
                continue
            rep.gbps[str(t)] = gb
            kept = m > best * (1 + min_gain)
            rep.trials.append(Trial(knob, v, m, tuple(runs), kept, ram))
            if kept:
                cur, best = t, m
    rep.tuning, rep.best = cur, best
    return rep
