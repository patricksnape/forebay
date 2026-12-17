"""Machine tuning: every knob that changes how fast the loader runs, never what it delivers.

The best values depend on the machine (cores, cache sizes, memory and PCIe bandwidth, NIC, store latency), so
they are runtime settings of a `Tuning`, grouped in sections, and never compiled in. Options that change the
batches (sizes, crops, codecs) stay on the lanes.

    t = forebay.Tuning(loader=forebay.tuning.Loader(threads=8))   # by hand
    rep = forebay.tune(pipe)                                      # measured on this machine, on this pipeline
    print(rep.text()); rep.tuning.save("~/.config/forebay/tuning-gpu0.json")
    pipe = pipe.to_torch("cuda:0", tuning=forebay.Tuning.load("~/.config/forebay/tuning-gpu0.json"))

A field left None keeps its default. Files are read only when you load them (no environment variables, no
implicit config). Pipeline.explain() shows the tuning in effect.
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
from typing import TYPE_CHECKING, Any, cast

from forebay.host import available_ram_bytes, cores, rss_bytes as _rss_bytes  # noqa: F401 (re-exported)
from forebay.options import CacheStore, Jpeg, Option, VideoDecode

if TYPE_CHECKING:
    from forebay import Pipeline
    from forebay.arrays import Library

_MB = 1 << 20


@dataclass(frozen=True)
class Loader:
    """Configure worker threads, batch prefetching and limits on queued batches.

    Args:
        threads: The decode and worker threads per lane. The default is this process's share of the cores:
            `forebay.host.cores()` divided among the data-parallel ranks on this machine and among the lanes of
            a device list.
        lookahead: The number of batches planned and read ahead of the one being delivered (default 4). More
            lookahead hides slow or variable reads at the cost of memory for the batches in flight. The video
            lane counts batches too, with at least 16 items in flight, or 32 in hybrid decode.
        max_batches_out: The finished batches the lanes hold at once, waiting for the consumer (default 4): the
            output buffers each lane makes before it waits for the consumer to release one. Each holds a full
            output buffer, so lowering it saves memory when batches are large, such as long video clips, at the
            cost of less slack when the consumer's step time varies. A loop that keeps more batches, such as a
            trainer holding an optimizer step's micro-batches for gradient accumulation, does not stall: when it
            holds every buffer and asks for the next batch, the lane makes another and keeps it.
        prefetch: The batches gathered, and passed through map stages, ahead of time on helper threads. The
            default is 2 when there are no map stages, so that the lanes' uploads and kernels are issued off the
            training loop's thread and its host synchronisations do not delay them. It is also 2 when every stage
            is one of forebay's own, such as `.transform`, whose work releases the GIL on the CPU as on the GPU,
            and when a stage does host work that releases the GIL, such as `.text` with a `forebay.text.Tokenizer`.
            Otherwise it is 0, and Python stages that hold the GIL run on the iterating thread. Each prefetched
            batch holds two more lane output buffers.
    """

    threads: int | None = None
    lookahead: int | None = None
    max_batches_out: int | None = None
    prefetch: int | None = None


@dataclass(frozen=True)
class IO:
    """Control how many reads can run concurrently and how large each request can be.

    Args:
        io_limit: The number of IO requests in flight at once (default 16). For a remote store, about the
            store's latency multiplied by the request rate you want.
        io_threads: The worker threads of a lane's IO runtime, which also copy page-cache hits and run
            transfers. Raise it when IO is the limiting stage and cores are idle.
        part_mb: The size in MiB above which a read is split into parts fetched in parallel (default 8).
            Smaller parts spread one large read over more connections or threads; larger parts reduce the
            overhead per request.
        max_inflight_mb: The MiB requested but not yet received, at most (default 512). Set it to about the
            target bandwidth multiplied by the round-trip time.
        coalesce_kb: Merge reads of one file or object at most this many KiB apart into one request, which
            also reads the bytes between them (default: 16 for local files, 256 for remote stores). A request to
            a remote store costs a round trip, worth hundreds of KiB of transfer, so wide gaps save requests. A
            local read costs a system call and every byte of the gap is still copied, so on an SSD a small gap
            is best. Raise it where a seek costs more than reading the gap: hard disks and network filesystems.
        inline_first: Poll a read of one part once on the calling task before handing it to the runtime
            (default off; on in the token lane). This helps readers of many small reads whose data is in the page
            cache, and hurts callers that issue many large reads from one task.
        read_arena_mb: Each lane's read arena, in MiB: the host memory the bytes of reads in flight land in, taken in
            full when the lane starts. By default the image and audio lanes size it from the batches in flight
            (twice their bytes, 32 to 256 MiB, for local item reads), and the other lanes and remote reads use
            256 MiB (the Python stage 512 MiB); window plans use at least `StorageWindow.memory_mb`. On a GPU the tensor
            lane's arena is pinned. Lower it when host memory is short; raise it when many large items are in
            flight. A window plan needs at least `4 x (pool_mb + block_mb) + 2 x block_mb`: a smaller value raises
            when the pipeline starts.
        cache_mb: A local cache of a remote dataset's reads, in MiB (default 0, off). A later epoch or run reads
            the cached items from the cache instead of the store. A full cache drops the items the plan reads
            furthest ahead, and does not keep an item read later than all of those, so a cache smaller than the
            dataset holds the items needed soonest. Window plans keep each block's reads, and video keeps its
            clips' bytes in 1 MiB pieces of each video. Image clips read without it. The batches never depend on
            it.
        cache_store: Where the cache keeps the items (default `forebay.CacheStore.DISK`): files on local disk,
            host memory for this run (`RAM`), or files the tensor lane reads straight into GPU memory
            (`GPU_DIRECT`).
        cache_dir: The directory of a cache on disk (default `~/.cache/forebay/data`). Each dataset gets its own
            directory inside it, which later runs use again. The processes of one machine can share it.
        cache_prefetch: Fetch the plan's coming reads into the cache while the lane's own reads leave the store
            idle (default on). Only items the cache would keep are fetched, up to an epoch ahead.
    """

    io_limit: int | None = None
    io_threads: int | None = None
    part_mb: float | None = None
    max_inflight_mb: float | None = None
    coalesce_kb: float | None = None
    read_arena_mb: float | None = None
    inline_first: bool | None = None
    cache_mb: float | None = None
    cache_store: CacheStore | None = None
    cache_dir: str | None = None
    cache_prefetch: bool | None = None


@dataclass(frozen=True)
class Image:
    """Tune the image lane.

    Args:
        staging_mb: The pinned staging memory per batch buffer, in MiB. The default, 0, sizes it to the output
            and grows it as needed. Items that do not fit spill to a slower path, which `explain()` reports.
            Clips of full frames need it set explicitly.
        staging_buffers: The pinned staging regions, which is the number of batches between IO and upload at
            once (default 6).
        decode_chunk: The decode jobs a decode thread takes from the shared queue at a time (default 1).
            Taking several with one lock reduces contention at high thread counts, at the cost of a few items of
            imbalance at the end of each batch.
        hw_jpeg_batch: With `jpeg=forebay.Jpeg.HARDWARE`, the images per batched nvJPEG call (default 64).
            Shorter chunks are padded to this size.
        hw_jpeg_workers: With `jpeg=forebay.Jpeg.HARDWARE`, the batched nvJPEG workers (default 4).
        gpu_huffman_px: With `jpeg=forebay.Jpeg.GPU`, images above this many pixels run nvJPEG's Huffman decode on
            the GPU, and smaller ones on the decode threads (default 1,000,000). Lower it when the CPU is the
            bottleneck and the GPU has room.
        gpu_pool_mb: With a window plan, the GPU decoded pool in MiB of VRAM (default 0, off). A later use of an
            image is then cut from the whole decoded image, with a fresh crop and flip, without decoding it
            again. With the pool on, every image is decoded whole at full resolution, whether it hits or misses,
            so the output never depends on the pool. `plan_view(resolve=True)` models its hits.
    """

    staging_mb: int | None = None
    staging_buffers: int | None = None
    decode_chunk: int | None = None
    hw_jpeg_batch: int | None = None
    hw_jpeg_workers: int | None = None
    gpu_huffman_px: int | None = None
    gpu_pool_mb: int | None = None


@dataclass(frozen=True)
class Video:
    """Tune the video lane.

    Args:
        sessions: The NVDEC decoder sessions per lane. The default is one per NVDEC engine of the GPU, and at least
            3 (`forebay.capabilities.nvdec_engines`: 5 on an A100, 7 on an H100). Each session holds device memory of
            its own, including a zero-filled buffer of one clip's output and its decoder's frames, so long
            high-resolution clips may need fewer sessions on a small GPU.
        cpu_decoders: The CPU decode workers with `decode=forebay.VideoDecode.CPU` or `HYBRID`. The default is
            the loader's threads on a CPU pipeline and half the cores on a GPU.
        cpu_decode_nice: In hybrid decode, the nice value of the CPU decode workers relative to the NVDEC
            sessions (default 5; 0 means the same priority). The sessions need a little CPU time for parsing and
            feeding to keep the decoder busy, and a full set of CPU decoders would otherwise take it.
        hybrid_extra_mb: In hybrid decode, the VRAM in MiB for the output batches that CPU workers decode ahead
            into (default 1024).
        gpu_pool_mb: The GPU decoded pool in MiB of VRAM (default 0, off). A clip's shown frames are kept at full
            resolution and serve later uses of the same frames of the same video. Keyframe-aligned clips of
            oversampled videos repeat and benefit; clips with random starts rarely do.
            `plan_view(resolve=True)` models its hits.
    """

    sessions: int | None = None
    cpu_decoders: int | None = None
    cpu_decode_nice: int | None = None
    hybrid_extra_mb: int | None = None
    gpu_pool_mb: int | None = None


@dataclass(frozen=True)
class Tensor:
    """Tune how the tensor lane streams large tensors through staging memory.

    Args:
        chunk_mb: The size of each streamed chunk, in MiB (default 1).
        local_staged_mb: For local files, the MiB staged in flight (default 8). Keep it small, so that staged
            chunks stay in the CPU's L3 cache between the read that fills them and the copy that drains them.
        remote_staged_mb: For remote stores, the MiB staged in flight (default 64). Set it to about the latency
            multiplied by the bandwidth.
        local_window: For local files, the chunks in flight for each streamed read (default 2).
        remote_window: For remote stores, the chunks in flight for each streamed read (default 8).
    """

    chunk_mb: float | None = None
    local_staged_mb: float | None = None
    remote_staged_mb: float | None = None
    local_window: int | None = None
    remote_window: int | None = None


@dataclass(frozen=True)
class Pools:
    """Size the host memory pools that keep decoded data for reuse.

    Args:
        decoded_pool_mb: The host decoded pool of the audio, patch and window lanes, in MiB (default 0, off). It
            keeps a row's decoded audio, a volume's decompressed chunks when patches are decompressed on the CPU, or
            an array's decoded chunks (`Pipeline.windows`), so that later uses skip reading and decoding. When it is
            full it drops the value the plan uses furthest ahead. The output never depends on the pool. `plan_view()`
            models the audio and patch lanes' hits in the `pool_hit` column.
    """

    decoded_pool_mb: int | None = None


@dataclass(frozen=True)
class Stages:
    """Tune the built-in stages when they run on the CPU.

    Args:
        threads: The worker threads of `.transform`, `.mixup`, `.mosaic` and `.heatmaps` on a CPU
            pipeline. The default is the process's cores. The pool belongs to the pipeline and is separate from
            the lanes' decode threads. GPU pipelines do not use it.
    """

    threads: int | None = None


@dataclass(frozen=True)
class Python:
    """Tune the Python lane (`Pipeline.python`), a decode lane (`Pipeline.lane`) and a window lane (`Pipeline.windows`).

    Args:
        threads: The threads that call `fn`, or that run the decoder or cut the windows (default 8).
        lookahead: The steps planned ahead (default 4).
        steps_in_flight: The steps whose reads run at once (default 2). With 1, each step's reads start after
            the previous step's finish.
    """

    threads: int | None = None
    lookahead: int | None = None
    steps_in_flight: int | None = None


@dataclass(frozen=True)
class Text:
    """Tune one `.text` stage. Pass it in `Tuning.text`, keyed by the stage's output name.

    Args:
        workers: The processes that tokenize batches in parallel. The default, 0, tokenizes on the thread that
            iterates the pipeline.
    """

    workers: int | None = None


#: The sections of a Tuning: field name to its class (`text` is a dict of `Text` by output name).
SECTIONS: dict[str, type] = {"loader": Loader, "io": IO, "image": Image, "video": Video, "tensor": Tensor,
                             "pools": Pools, "stages": Stages, "python": Python}
#: Knobs whose values are enums, by (section, knob): saved as their `.value`, read back as members.
_ENUMS: dict[tuple[str, str], type[Option]] = {("io", "cache_store"): CacheStore}


@dataclass(frozen=True)
class Tuning:
    """Every knob that changes how fast the loader runs and never what it delivers, in sections.

    The best values depend on the machine (cores, cache sizes, memory and PCIe bandwidth, NIC, store latency):
    measure them with [`forebay.tune`][forebay.tune], save them with `save`, and pass the loaded tuning to an
    output (`pipe.to_torch(tuning=)`). Every field defaults to `None`, which keeps the default. Files are read
    only when you call `load` (no environment variables, no implicit config). `Pipeline.explain()` shows the
    tuning in effect.

    ```python
    t = forebay.Tuning(loader=forebay.tuning.Loader(threads=12),
                       image=forebay.tuning.Image(staging_buffers=8),
                       text={"caption": forebay.tuning.Text(workers=4)})
    rep = forebay.tune(pipe)                                      # measured on this machine and pipeline
    rep.tuning.save("~/.config/forebay/tuning-gpu0.json")
    pipe = pipe.to_torch("cuda:0", tuning=forebay.Tuning.load("~/.config/forebay/tuning-gpu0.json"))
    ```

    A knob is named by its section and field, `"loader.threads"` (`"text.caption.workers"` for a text
    stage): in `set()`, in `forebay.tune`'s grid and report, and in saved files.

    Args:
        loader: [`Loader`][forebay.tuning.Loader]: threads, look-ahead, batches out, prefetch.
        io: [`IO`][forebay.tuning.IO]: concurrency, the IO runtime, request sizes.
        image: [`Image`][forebay.tuning.Image]: the image lane's staging, decode queue, nvJPEG, GPU pool.
        video: [`Video`][forebay.tuning.Video]: NVDEC sessions, CPU decoders, hybrid decode, GPU pool.
        tensor: [`Tensor`][forebay.tuning.Tensor]: the tensor lane's streaming.
        pools: [`Pools`][forebay.tuning.Pools]: host decoded pools (audio, patches).
        stages: [`Stages`][forebay.tuning.Stages]: the built-in stages' threads on the CPU.
        python: [`Python`][forebay.tuning.Python]: the Python lane.
        text: [`Text`][forebay.tuning.Text] per `.text` stage, by its output name.
    """

    loader: Loader = field(default_factory=Loader)
    io: IO = field(default_factory=IO)
    image: Image = field(default_factory=Image)
    video: Video = field(default_factory=Video)
    tensor: Tensor = field(default_factory=Tensor)
    pools: Pools = field(default_factory=Pools)
    stages: Stages = field(default_factory=Stages)
    python: Python = field(default_factory=Python)
    text: Mapping[str, Text] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name, cls in SECTIONS.items():
            if not isinstance(getattr(self, name), cls):
                raise TypeError(f"forebay.Tuning({name}=): a forebay.tuning.{cls.__name__} "
                                f"(got {type(getattr(self, name)).__name__})")
        for k, v in self.text.items():
            if not isinstance(k, str) or not isinstance(v, Text):  # type: ignore[redundant-expr]  # (callers' types)
                raise TypeError("forebay.Tuning(text=): {output name: forebay.tuning.Text(...)}")

    def get(self, knob: str) -> Any:
        """Return the value of `knob`, named like `"loader.threads"` or `"text.caption.workers"`, or `None` when it is not set."""
        parts = knob.split(".")
        if parts[0] == "text":
            t = self.text.get(parts[1])
            return None if t is None else getattr(t, parts[2])
        return getattr(getattr(self, parts[0]), parts[1])

    def with_knob(self, knob: str, value: Any) -> Tuning:
        """Return this tuning with `knob` (`"loader.threads"`, `"text.caption.workers"`) set to `value`."""
        parts = knob.split(".")
        if parts[0] == "text":
            text = dict(self.text)
            text[parts[1]] = replace(text.get(parts[1], Text()), **{parts[2]: value})
            return replace(self, text=text)
        if parts[0] not in SECTIONS or len(parts) != 2:
            raise ValueError(f"unknown tuning knob {knob!r}")
        return replace(self, **{parts[0]: replace(getattr(self, parts[0]), **{parts[1]: value})})

    def set(self) -> dict[str, Any]:
        """Return the knobs that are set, by dotted name (`{"loader.threads": 8, ...}`)."""
        out: dict[str, Any] = {}
        for name in SECTIONS:
            for k, v in asdict(getattr(self, name)).items():
                if v is not None:
                    out[f"{name}.{k}"] = v
        for out_name, t in self.text.items():
            for k, v in asdict(t).items():
                if v is not None:
                    out[f"text.{out_name}.{k}"] = v
        return out

    def pipeline_overrides(self) -> dict[str, Any]:
        """Return the `Pipeline` fields this tuning decides: the loader's knobs and the IO concurrency.

        Every one of them, unset ones at their defaults, so a pipeline's knobs are always its tuning's."""
        lo = self.loader
        return {"_threads": lo.threads, "_prefetch": lo.prefetch,
                "_lookahead": 4 if lo.lookahead is None else lo.lookahead,
                "_max_batches_out": 4 if lo.max_batches_out is None else lo.max_batches_out,
                "_io_limit": 16 if self.io.io_limit is None else self.io.io_limit}

    def lane_kw(self, lane: str) -> dict[str, int]:
        """Return the lane arguments that live outside the IO tuning dict: decoded and GPU pools.

        Args:
            lane: `"audio"`, `"patches"`, `"video"` or `"image"`; other lanes get none."""
        if lane in ("audio", "patches") and self.pools.decoded_pool_mb is not None:
            return {"decoded_pool_mb": int(self.pools.decoded_pool_mb)}
        if lane == "video" and self.video.gpu_pool_mb is not None:
            return {"gpu_pool_mb": int(self.video.gpu_pool_mb)}
        if lane == "image" and self.image.gpu_pool_mb is not None:
            return {"gpu_pool_mb": int(self.image.gpu_pool_mb)}
        return {}

    def as_kw(self) -> dict[str, int | bool | str]:
        """Return the lanes' `tuning` argument: the IO knobs under the lanes' names, sizes in bytes."""
        def b(v: float | None) -> int | None:
            return None if v is None else int(v * _MB)

        io, im, te, vi = self.io, self.image, self.tensor, self.video
        kw = dict(io_threads=io.io_threads, part_size=b(io.part_mb), chunk=b(te.chunk_mb),
                  local_staged=b(te.local_staged_mb), remote_staged=b(te.remote_staged_mb),
                  local_window=te.local_window, remote_window=te.remote_window, inline_first=io.inline_first,
                  max_inflight_bytes=b(io.max_inflight_mb),
                  coalesce_gap=None if io.coalesce_kb is None else int(io.coalesce_kb * 1024),
                  staging_buffers=im.staging_buffers,
                  decode_chunk=im.decode_chunk, hw_jpeg_batch=im.hw_jpeg_batch, hw_jpeg_workers=im.hw_jpeg_workers,
                  gpu_huffman_px=im.gpu_huffman_px,
                  read_arena=b(io.read_arena_mb), cpu_decode_nice=vi.cpu_decode_nice,
                  hybrid_extra_mb=vi.hybrid_extra_mb, cache=b(io.cache_mb),
                  cache_store=None if io.cache_store is None else io.cache_store.value,
                  cache_dir=None if io.cache_dir is None else os.path.expanduser(io.cache_dir),
                  cache_prefetch=io.cache_prefetch)
        return {k: v for k, v in kw.items() if v is not None}

    def save(self, path: str, note: str | None = None) -> str:
        """Write the set knobs to a JSON file (sections as objects), creating its directory.

        Args:
            path: Destination; `~` is expanded.
            note: Free text stored beside the tuning (for example the machine and pipeline it was measured on).

        Returns:
            The expanded path written."""
        nested: dict[str, Any] = {}
        for knob, v in self.set().items():
            *keys, last = knob.split(".")
            d = nested
            for k in keys:
                d = d.setdefault(k, {})
            d[last] = v.value if isinstance(v, Option) else v
        path = os.path.expanduser(path)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump({"tuning": nested, "note": note}, f, indent=1)
        return path

    @staticmethod
    def load(path: str) -> Tuning:
        """Read a tuning saved by `save`.

        Args:
            path: JSON file; `~` is expanded.

        Returns:
            The loaded `Tuning`.

        Raises:
            ValueError: The file has sections or keys that are not `Tuning`'s."""
        with open(os.path.expanduser(path)) as f:
            d = json.load(f)
        d = d.get("tuning", d)
        unknown = set(d) - set(SECTIONS) - {"text"}
        if unknown:
            raise ValueError(f"{path}: unknown tuning sections {sorted(unknown)}")
        kw: dict[str, Any] = {}
        for name, cls in SECTIONS.items():
            if name in d:
                bad = set(d[name]) - {f.name for f in fields(cast(Any, cls))}
                if bad:
                    raise ValueError(f"{path}: unknown keys {sorted(bad)} in section {name!r}")
                kw[name] = cls(**{k: _ENUMS[name, k](v) if (name, k) in _ENUMS else v for k, v in d[name].items()})
        if "text" in d:
            kw["text"] = {k: Text(**v) for k, v in d["text"].items()}
        return Tuning(**kw)

    def __str__(self) -> str:
        s = self.set()
        return "Tuning(" + ", ".join(f"{k}={v}" for k, v in s.items()) + ")" if s else "Tuning(defaults)"


@dataclass(frozen=True)
class Trial:
    """One knob value that `forebay.tune` measured.

    Args:
        knob: The knob varied, by dotted name (`"loader.threads"`).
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
        notes: Settings `tune` does not measure but suggests: for a remote dataset without a cache, the cache to add
            (it pays off from the second epoch, past what `tune` runs, and is the user's choice).
    """
    tuning: Tuning
    baseline: float
    best: float
    unit: str
    trials: list[Trial] = field(default_factory=list)
    gbps: dict[str, float] = field(default_factory=dict)
    ram_budget_gb: float = 0.0
    notes: list[str] = field(default_factory=list)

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
        lines += [f"- {n}" for n in self.notes]
        return "\n".join(lines)


def _lanes(pipe: "Pipeline") -> set[str]:
    k: set[str] = set()
    if pipe._python is not None:
        return {"python", "windows"} if pipe._engine_kind() == "windows" else {"python"}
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
        Dotted knob name (`"loader.threads"`) to the ascending values to try. Remote sources get remote knobs
        (`tensor.remote_staged_mb`, `tensor.remote_window`, `io.io_limit`), local ones local knobs."""
    lanes = _lanes(pipe)
    uri = pipe.plan.source.uri
    remote = "://" in uri and not uri.startswith("file://")
    g: dict[str, list[int]] = {}
    c = cores()
    if "tensor" in lanes:
        if remote:
            g["tensor.remote_staged_mb"] = [32, 64, 128, 256]
            g["tensor.remote_window"] = [4, 8, 16]
        else:
            g["tensor.local_staged_mb"] = [4, 8, 16, 32]
            g["tensor.local_window"] = [1, 2, 4]
    if "python" in lanes:
        g["python.steps_in_flight"] = [1, 2, 3, 4]
        g["python.threads"] = sorted({max(2, c // 2), c, 2 * c})
    if lanes & {"image", "patches", "audio"}:
        # (A100 box: as-is peaked at 3/4 of the cores, a primed dataset at all of them)
        g["loader.threads"] = sorted({max(2, c // 2), max(2, 3 * c // 4), c, 3 * c // 2})
    if "image" in lanes:
        g["image.staging_buffers"] = [2, 3, 4, 6, 8]
        g["image.decode_chunk"] = [1, 4, 8, 16]
        assert pipe._image is not None  # (the "image" lane)
        if pipe._image.jpeg == Jpeg.HARDWARE:
            g["image.hw_jpeg_batch"] = [16, 32, 64, 128]
            g["image.hw_jpeg_workers"] = [1, 2, 3, 4]
        if pipe._image.jpeg == Jpeg.GPU:
            g["image.gpu_huffman_px"] = [250_000, 1_000_000, 4_000_000]
    if "video" in lanes and pipe._video is not None:
        if pipe._video.decode != VideoDecode.CPU and pipe._device is not None:
            g["video.sessions"] = [2, 3, 5, 8]   # (one per NVDEC engine and then some: the A100 has 5)
        if pipe._video.decode != VideoDecode.NVDEC:
            g["video.cpu_decoders"] = sorted({max(1, c // 4), max(1, c // 2), max(1, 2 * c // 3), max(1, 5 * c // 6)})
            # Hybrid: CPU workers decode further ahead with more look-ahead and output batches (primed whole
            # videos: look-ahead 64 +7%, plus a 2 GiB budget +15% for 1 GB more VRAM). (Video look-ahead counts
            # batches, at least 16 and 32 items in hybrid.)
            g["loader.lookahead"] = [16, 32, 64, 128]
            if pipe._device is not None:  # (a CPU pipeline has no hybrid output batches)
                g["video.hybrid_extra_mb"] = [512, 1024, 2048]
    for out in pipe._text_outputs():
        g[f"text.{out}.workers"] = [0, 1, 2, 4]
    # Remote stores are latency-bound: requests in flight (io_limit, the scheduler's starting concurrency) and
    # batches read ahead are the levers (S3 + 20 ms: images at 1 GET each kept 6 decode threads 26% busy at the
    # local grid's values).
    g.setdefault("loader.lookahead", [4, 8, 16, 32] if remote else [2, 4, 8])
    if remote:
        g["io.io_limit"] = [16, 32, 64, 128]
    g["io.io_threads"] = [1, 2, 4, 6, 8]
    g["io.part_mb"] = [1, 2, 8, 32]
    if not remote:
        # (Page-cache hits read inline instead of on a task of their own: within run-to-run noise on a 6-core
        # Ryzen's image lane, so measured per machine.)
        g["io.inline_first"] = [False, True]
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
    p = pipe.tuned(tuning) if tuning is not None else pipe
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
            n += pipe.plan.local_batch_size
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

    Tune the pipeline with its output call (`to_torch("cuda")`, `to_jax(...)`): a pipeline without one runs on
    the CPU, where decode workers, look-ahead and the stages are sized differently, and its best values can slow the
    GPU path down. Without an output device on a machine with a GPU, `tune` warns.

    Args:
        pipe: The pipeline to tune, as it will run.
        grid: Dotted knob name (`"loader.threads"`) to the values to try, in sweep order. Default:
            `default_grid(pipe)`.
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
    if getattr(pipe, "_device", None) is None and not getattr(pipe, "_devices", ()):
        from forebay.capabilities import gpu_available

        if gpu_available():
            import warnings

            warnings.warn("forebay.tune: this pipeline has no output device, so the CPU path is measured. If it will "
                          "run on a GPU, tune it as it runs: forebay.tune(pipe.to_torch('cuda')); the two paths "
                          "size decode workers and look-ahead differently", stacklevel=2)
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
            if cur.get(knob) == v:
                continue
            t = cur.with_knob(knob, v)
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
    rep.notes += _cache_notes(pipe, cur)
    return rep


def _cache_notes(pipe: "Pipeline", t: Tuning) -> list[str]:
    """Return the cache to add for a remote dataset with no cache in `t`, as a note.

    Modelled from the plan, not measured: a cache pays off from the second epoch."""
    from forebay.resources import cache_note, epoch_bytes, is_remote, suggest_cache

    if not is_remote(pipe) or t.io.cache_mb:
        return []
    c = suggest_cache(pipe, epoch_bytes(pipe), available_ram_bytes())
    return [] if c is None else [cache_note(c) + " (modelled from the plan; not measured by tune)"]
