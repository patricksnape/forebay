"""Machine tuning: every knob that changes how fast the loader runs, never what it delivers.

The best values depend on the machine (cores, cache sizes, memory and PCIe bandwidth, NIC, store
latency), so they are runtime settings of a `Tuning`, grouped in sections, and never compiled in.
Options that change the batches (sizes, crops, codecs) stay on the engines.

    t = forebay.Tuning(loader=forebay.tuning.Loader(threads=8))   # by hand
    rep = forebay.tune(pipe)                                      # measured here, on this pipeline
    print(rep); rep.tuning.save("~/.config/forebay/tuning-gpu0.json")
    pipe = pipe.to_torch("cuda:0", tuning=forebay.Tuning.load("~/.config/forebay/tuning-gpu0.json"))

A field left None keeps its default. Files are read only when you load them (no environment
variables, no implicit config). Pipeline.explain() shows the tuning in effect.
"""

from __future__ import annotations

import gc
import json
import math
import os
import statistics
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from forebay._checks import (
    fields as check_fields,
    not_negative,
    one_or_more,
    positive,
    zero_or_more,
)
from forebay._paths import path_str
from forebay import errors
from forebay.host import available_ram_bytes, cores, rss_bytes as _rss_bytes  # noqa: F401
from forebay.options import CacheStore, On, Option, Placement, VideoDecode

if TYPE_CHECKING:
    from forebay import Dataset, Pipeline
    from forebay._arrays import Library

_MB = 1 << 20


@dataclass(frozen=True)
class Loader:
    """Set the number of threads and how many batches are prepared ahead.

    Args:
        threads: The decode threads of each engine. The default is this process's share of the
            machine's cores. Transforms of a CPU pipeline run on threads of their own
            (`forebay.tuning.Stages(threads=)`).
        lookahead: How many batches ahead to start reading (default 4). More hides slow or uneven
            reads, and uses more memory. The video engine keeps at least 16 clips in flight, or 32
            with hybrid decoding.
        max_batches_out: How many finished batches each engine may hold (default 4). Lower it to
            save memory when batches are large. If your loop keeps more batches than this, for
            example to accumulate gradients, forebay allocates more instead of waiting.
        prefetch: How many batches to collect, and pass through `.map` functions, ahead of the loop
            on helper threads. The default is 2, or 0 when the pipeline has Python functions that
            hold the GIL, which then run in the loop's thread. Each prefetched batch needs two more
            output buffers (one, when `.transform` on a single image column is the only stage: the
            engine's own thread then finishes the batches).
        placement: The CPU cores the pipeline's threads run on (default `Placement.ANYWHERE`).
            `Placement.LOOP_CACHE` keeps them on the cores that share a cache with the training
            loop, which helps small batches of tokens and tensors on processors with several such
            groups of cores. It leaves the other cores idle, so it slows image and video decoding.
            The loop's own thread is not restricted. Linux only; elsewhere it has no effect.

    Raises:
        ValueError: A value is out of its range."""

    threads: int | None = None
    lookahead: int | None = None
    max_batches_out: int | None = None
    prefetch: int | None = None
    placement: Placement | None = None

    def __post_init__(self) -> None:
        check_fields(one_or_more, self, "threads lookahead max_batches_out", "forebay.tuning.")
        check_fields(zero_or_more, self, "prefetch", "forebay.tuning.")


@dataclass(frozen=True)
class Retry:
    """Set how long and how often a failing read of a remote store is sent again.

    A read that fails for a reason that may pass (a lost connection, a server error, or the store
    asking for fewer requests) is sent again after a wait that doubles each time, with some
    randomness. The loop waits meanwhile, and no sample is replaced. When a read has failed for
    `timeout_ms`, the loop raises [`ReadFailed`][forebay.errors.ReadFailed]. Errors that do not
    pass, such as a missing object or refused access, fail at once.

    ```python
    # Wait out an hour's maintenance of the store.
    tuning = forebay.Tuning(
        io=forebay.tuning.IO(retry=forebay.tuning.Retry(timeout_ms=3_600_000))
    )
    ```

    Args:
        timeout_ms: How long a read may keep failing before the loop raises. At most two minutes
            while the store has not answered any read, as when its address is wrong.
        first_wait_ms: The first wait after a lost connection or a server error.
        max_wait_ms: The longest such wait.
        overload_first_wait_ms: The first wait when the store is overloaded: HTTP 429 or 503, or
            S3's `SlowDown`. The engine also sends fewer requests at once.
        overload_max_wait_ms: The longest such wait."""

    timeout_ms: float = 1_800_000
    first_wait_ms: float = 20
    max_wait_ms: float = 2_000
    overload_first_wait_ms: float = 500
    overload_max_wait_ms: float = 30_000

    def __post_init__(self) -> None:
        for f in fields(self):
            if not 0 <= getattr(self, f.name) < 1e12:
                raise ValueError(
                    f"Retry({f.name}={getattr(self, f.name)}): milliseconds, 0 or more"
                )


@dataclass(frozen=True)
class IO:
    """Set how many reads run at once, how large they are, and whether to cache remote data locally.

    ```python
    # Keep up to 200 GB of a remote dataset on local disk.
    tuning = forebay.Tuning(
        io=forebay.tuning.IO(cache_mb=200_000, cache_dir="/nvme/forebay")
    )
    pipe = pipe.to_torch("cuda:0", tuning=tuning)
    ```

    None of these settings changes the batches. [Reuse and caching](../concepts/reuse.md) explains
    the cache, and [Memory and caching](../concepts/memory.md) the read arena.

    Args:
        io_limit: How many requests to start with in flight at once (default 16). The engine then
            raises the number while that makes reads faster, and lowers it when the store is
            overloaded. For an object store, start from its latency multiplied by the request rate
            you need: 50 ms at 1,000 requests per second needs 50.
        io_threads: The threads that run IO. Raise it when reading is the bottleneck and cores are
            idle.
        part_mb: Split reads larger than this many MiB into parts fetched at the same time (default
            8).
        max_inflight_mb: The most data requested but not yet received, in MiB (default 512). Set it
            to about the bandwidth multiplied by the round-trip time.
        coalesce_kb: Merge reads of one file that are at most this many KiB apart into one request,
            which also reads the bytes between them. The default is 16 for local files and 256 for
            remote stores, where each request costs a round trip. Raise it for hard disks and
            network filesystems, where a seek costs more than reading the gap.
        read_arena_mb: The host memory that each engine reads into, in MiB, allocated when the
            engine starts. By default it is sized from the batches in flight for local images and
            audio (32 to 256), and is 256 otherwise, or 512 for `.python`. Window plans need at
            least `4 * (pool_mb + block_mb) + 2 * block_mb`, and a smaller value raises.
        inline_first: Try each small read on the calling thread first. This helps when many small
            reads are already in the page cache, and hurts when reads are large. On by default only
            for tokens.
        cache_mb: Cache this many MiB of a remote dataset locally (default 0, off). When the cache
            is full, it keeps the data that the plan needs soonest.
        cache_store: Where the cache is kept: on disk (`CacheStore.DISK`, the default), in memory
            (`RAM`), or on disk and read directly into GPU memory (`GPU_DIRECT`).
        cache_dir: The directory of an on-disk cache (default `~/.cache/forebay/data`). Later runs
            reuse it, and several processes can share it.
        cache_prefetch: Fill the cache ahead of time when the store is idle (default on).
        retry: How a failing read of a remote store is sent again ([`Retry`][forebay.tuning.Retry]):
            by default for up to 30 minutes.

    Raises:
        ValueError: A value is out of its range."""

    io_limit: int | None = None
    io_threads: int | None = None
    part_mb: float | None = None
    max_inflight_mb: float | None = None
    coalesce_kb: float | None = None
    read_arena_mb: float | None = None
    inline_first: bool | None = None
    cache_mb: float | None = None
    cache_store: CacheStore | None = None
    cache_dir: str | os.PathLike[str] | None = None
    cache_prefetch: bool | None = None
    retry: Retry | None = None

    def __post_init__(self) -> None:
        check_fields(one_or_more, self, "io_limit io_threads", "forebay.tuning.")
        check_fields(positive, self, "part_mb max_inflight_mb read_arena_mb", "forebay.tuning.")
        check_fields(not_negative, self, "coalesce_kb cache_mb", "forebay.tuning.")
        if self.cache_dir is not None:
            object.__setattr__(self, "cache_dir", path_str(self.cache_dir))


@dataclass(frozen=True)
class Image:
    """Tune the image engine.

    Args:
        staging_mb: The pinned staging memory per batch buffer, in MiB. The default, 0, sizes it to
            the output and grows it as needed. Items that do not fit spill to a slower path, which
            `explain()` reports. Clips of full frames need it set explicitly.
        staging_buffers: The pinned staging regions, which is the number of batches between IO and
            upload at once (default 6).
        decode_chunk: The decode jobs a decode thread takes from the shared queue at a time (default
            1). Taking several with one lock reduces contention at high thread counts, at the cost
            of a few items of imbalance at the end of each batch.
        hw_jpeg_batch: With `jpeg=forebay.On.HARDWARE`, the images per batched nvJPEG call
            (default 64). Shorter chunks are padded to this size.
        hw_jpeg_workers: With `jpeg=forebay.On.HARDWARE`, the batched nvJPEG workers (default 4).
        gpu_huffman_px: With `jpeg=forebay.On.GPU`, images above this many pixels run nvJPEG's
            Huffman decode on the GPU, and smaller ones on the decode threads (default 1,000,000).
            Lower it when the CPU is the bottleneck and the GPU has room.
        gpu_pool_mb: With a window plan, the GPU decoded pool in MiB of VRAM (default 0, off). A
            later use of an image is then cut from the whole decoded image, with a fresh crop and
            flip, without decoding it again. With the pool on, every image is decoded whole at full
            resolution, whether it hits or misses, so the output never depends on the pool.
            `plan_view(resolve=True)` models its hits.

    Raises:
        ValueError: A value is out of its range.
    """

    staging_mb: int | None = None
    staging_buffers: int | None = None
    decode_chunk: int | None = None
    hw_jpeg_batch: int | None = None
    hw_jpeg_workers: int | None = None
    gpu_huffman_px: int | None = None
    gpu_pool_mb: int | None = None

    def __post_init__(self) -> None:
        check_fields(
            one_or_more,
            self,
            "staging_buffers decode_chunk hw_jpeg_batch hw_jpeg_workers",
            "forebay.tuning.",
        )
        check_fields(zero_or_more, self, "staging_mb gpu_huffman_px gpu_pool_mb", "forebay.tuning.")


@dataclass(frozen=True)
class Video:
    """Tune the video engine.

    Args:
        sessions: The NVDEC decoder sessions per engine. The default is one per NVDEC engine of the
            GPU, and at least 3 (`forebay.capabilities.nvdec_engines`: 5 on an A100, 7 on an H100).
            Each session holds its decoder's frames in device memory, so high-resolution videos may
            need fewer sessions on a small GPU.
        cpu_decoders: The CPU decode workers with `decode=forebay.VideoDecode.CPU` or `HYBRID`. The
            default is the loader's threads with `CPU`, several cameras sharing the cores, and half
            the cores with `HYBRID`.
        cpu_decode_nice: In hybrid decode, the nice value of the CPU decode workers relative to the
            NVDEC sessions (default 5; 0 means the same priority). The sessions need a little CPU
            time for parsing and feeding to keep the decoder busy, and a full set of CPU decoders
            would otherwise take it.
        hybrid_extra_mb: In hybrid decode, the VRAM in MiB for the output batches that CPU workers
            decode ahead into (default 1024).
        gpu_pool_mb: The GPU decoded pool in MiB of VRAM (default 0, off). A clip's shown frames are
            kept at full resolution and serve later uses of the same frames of the same video.
            Keyframe-aligned clips of oversampled videos repeat and benefit; clips with random
            starts rarely do. `plan_view(resolve=True)` models its hits.

    Raises:
        ValueError: A value is out of its range.
    """

    sessions: int | None = None
    cpu_decoders: int | None = None
    cpu_decode_nice: int | None = None
    hybrid_extra_mb: int | None = None
    gpu_pool_mb: int | None = None

    def __post_init__(self) -> None:
        check_fields(one_or_more, self, "sessions cpu_decoders", "forebay.tuning.")
        check_fields(
            zero_or_more, self, "cpu_decode_nice hybrid_extra_mb gpu_pool_mb", "forebay.tuning."
        )


@dataclass(frozen=True)
class Tensor:
    """Tune how the tensor engine streams large tensors through staging memory.

    Args:
        chunk_mb: The size of each streamed chunk, in MiB (default 1).
        local_staged_mb: For local files, the MiB staged in flight (default 8). Keep it small, so
            that staged chunks stay in the CPU's L3 cache between the read that fills them and the
            copy that drains them.
        remote_staged_mb: For remote stores, the MiB staged in flight (default 64). Set it to about
            the latency multiplied by the bandwidth.
        local_window: For local files, the chunks in flight for each streamed read (default 2).
        remote_window: For remote stores, the chunks in flight for each streamed read (default 8).
        pinned_mb: On a GPU, the pinned host memory, in MiB, that the items of a
            `forebay.Codec.FBZC` column decompressed on the CPU go into, for their upload (default
            256). Past it an item is decompressed into pageable memory and copied once more on
            upload.

    Raises:
        ValueError: A value is out of its range.
    """

    chunk_mb: float | None = None
    local_staged_mb: float | None = None
    remote_staged_mb: float | None = None
    local_window: int | None = None
    remote_window: int | None = None
    pinned_mb: float | None = None

    def __post_init__(self) -> None:
        check_fields(positive, self, "chunk_mb local_staged_mb remote_staged_mb", "forebay.tuning.")
        check_fields(one_or_more, self, "local_window remote_window", "forebay.tuning.")
        check_fields(not_negative, self, "pinned_mb", "forebay.tuning.")


@dataclass(frozen=True)
class Pools:
    """Keep decoded data in memory, so that later uses of it need no reading or decoding.

    Args:
        decoded_pool_mb: The size of the pool for audio, patches and array windows, in MiB (default
            0, off). When it is full, it drops the data that the plan needs furthest ahead. The
            batches do not depend on it.
        gpu_pool_mb: The size of a pool in GPU memory, in MiB. Patches decompressed on the GPU
            use 256 MiB by default. Set this to 0 to disable caching. Other engines default to 0.
            For patches it keeps
            the volume chunks decompressed there (`decompress=forebay.On.GPU`), and later
            patches are cut from it with no read, upload or decompression; it works as
            `decoded_pool_mb` does,
            and a pipeline takes one of the two. For `forebay.Tensor` columns of raw items it keeps
            every row, when they all fit: they are loaded once, and each batch is gathered on the
            GPU.

    Raises:
        ValueError: A value is out of its range."""

    decoded_pool_mb: int | None = None
    gpu_pool_mb: int | None = None

    def __post_init__(self) -> None:
        check_fields(zero_or_more, self, "decoded_pool_mb gpu_pool_mb", "forebay.tuning.")


@dataclass(frozen=True)
class Stages:
    """Set the threads that run transforms on a CPU pipeline.

    Args:
        threads: The threads of `.transform`, `.mixup`, `.mosaic` and `.heatmaps` (default: all of
            the process's cores). They are separate from the decode threads. GPU pipelines do not
            use them.

    Raises:
        ValueError: A value is out of its range."""

    threads: int | None = None

    def __post_init__(self) -> None:
        check_fields(one_or_more, self, "threads", "forebay.tuning.")


@dataclass(frozen=True)
class Python:
    """Tune the engines on Python-managed threads: `forebay.Python`, decoders and Zarr windows.

    Args:
        threads: The threads that call your function, run the decoder or cut the windows (default
            8).
        lookahead: How many steps ahead to plan (default 4).
        steps_in_flight: How many steps to read at once, and for a decoder also to decode at once
            where a step takes 2 ms or more (default 2; `forebay.Python` and decoders: the window
            engine reads `lookahead` steps at once).
        pinned_mb: A decode engine on a GPU: the pinned host memory, in MiB, that it decodes the
            outputs into and uploads them from, ahead of the loop. The default sizes it to the steps
            the engine holds: `(lookahead + steps_in_flight + 2)` times the largest step's bytes so
            far (the first step goes through pageable memory). Past it, a step's outputs go to
            pageable memory and are copied once more on upload; a decode never waits for it.

    Raises:
        ValueError: A value is out of its range.
    """

    threads: int | None = None
    lookahead: int | None = None
    steps_in_flight: int | None = None
    pinned_mb: float | None = None

    def __post_init__(self) -> None:
        check_fields(one_or_more, self, "threads lookahead steps_in_flight", "forebay.tuning.")
        check_fields(not_negative, self, "pinned_mb", "forebay.tuning.")


@dataclass(frozen=True)
class Text:
    """Tune one `forebay.Text` source's tokenizer.

    Pass it as `Tuning(text={key: Text(...)})`, where `key` is the key of the tokens
    (`forebay.keys.tokens_of(name)`).

    Args:
        workers: The number of processes that tokenize. The default, 0, tokenizes without extra
            processes.

    Raises:
        ValueError: A value is out of its range."""

    workers: int | None = None

    def __post_init__(self) -> None:
        check_fields(zero_or_more, self, "workers", "forebay.tuning.")


#: The sections of a Tuning: field name to its class (`text` is a dict of `Text` by output name).
SECTIONS: dict[str, type] = {
    "loader": Loader,
    "io": IO,
    "image": Image,
    "video": Video,
    "tensor": Tensor,
    "pools": Pools,
    "stages": Stages,
    "python": Python,
}
#: Knobs whose values are enums, by (section, knob): saved as their `.value`, read back as members.
_ENUMS: dict[tuple[str, str], type[Option]] = {
    ("io", "cache_store"): CacheStore,
    ("loader", "placement"): Placement,
}


@dataclass(frozen=True)
class Tuning:
    """Settings that change how fast a pipeline runs, and never what it delivers.

    The best values depend on the machine. [`forebay.tune`][forebay.tune] measures them:

    ```python
    report = forebay.tune(pipe.to_torch("cuda:0"))
    report.tuning.save("tuning.json")

    pipe = pipe.to_torch("cuda:0", tuning=forebay.Tuning.load("tuning.json"))
    ```

    You can also set them yourself. Settings that you leave out keep their defaults:

    ```python
    tuning = forebay.Tuning(
        loader=forebay.tuning.Loader(threads=12),
        text={"caption_tokens": forebay.tuning.Text(workers=4)},
    )
    ```

    Reports, saved files and `tune`'s grid write a setting as its section and name, such as
    `loader.threads`. See [Tuning](../concepts/tuning.md).

    Args:
        loader: Threads and prefetching. See [`Loader`][forebay.tuning.Loader].
        io: Reads and the local cache. See [`IO`][forebay.tuning.IO].
        image: The image engine. See [`Image`][forebay.tuning.Image].
        video: The video engine. See [`Video`][forebay.tuning.Video].
        tensor: The tensor engine. See [`Tensor`][forebay.tuning.Tensor].
        pools: Decoded data kept in host memory. See [`Pools`][forebay.tuning.Pools].
        stages: Transforms on the CPU. See [`Stages`][forebay.tuning.Stages].
        python: `forebay.Python`, decoders and Zarr windows. See [`Python`][forebay.tuning.Python].
        text: One [`Text`][forebay.tuning.Text] per tokenizing `forebay.Text` source, by the key of
            its tokens."""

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
                raise TypeError(
                    f"forebay.Tuning({name}=): a forebay.tuning.{cls.__name__} "
                    f"(got {type(getattr(self, name)).__name__})"
                )
        for k, v in self.text.items():
            if not isinstance(k, str) or not isinstance(v, Text):  # type: ignore[redundant-expr]  # (callers' types)
                raise TypeError("forebay.Tuning(text=): {output name: forebay.tuning.Text(...)}")

    def get(self, knob: str) -> Any:
        """Return the value of `knob`, or `None` when it is not set.

        Args:
            knob: Its dotted name, such as `"loader.threads"` or `"text.caption.workers"`."""
        parts = knob.split(".")
        if parts[0] == "text":
            t = self.text.get(parts[1])
            return None if t is None else getattr(t, parts[2])
        return getattr(getattr(self, parts[0]), parts[1])

    def with_knob(self, knob: str, value: Any) -> Tuning:
        """Return this tuning with `knob` set to `value`.

        Args:
            knob: Its dotted name, such as `"loader.threads"` or `"text.caption.workers"`.
            value: The value.

        Raises:
            ValueError: There is no such knob."""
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
        """Return the `Pipeline` fields this tuning decides: the loader's knobs and IO concurrency.

        Every one of them, unset ones at their defaults, so a pipeline's knobs are always its
        tuning's."""
        lo = self.loader
        return {
            "_threads": lo.threads,
            "_prefetch": lo.prefetch,
            "_lookahead": 4 if lo.lookahead is None else lo.lookahead,
            "_max_batches_out": 4 if lo.max_batches_out is None else lo.max_batches_out,
            "_io_limit": 16 if self.io.io_limit is None else self.io.io_limit,
        }

    def _engine_kw(self, engine: str) -> dict[str, int]:
        """Return the engine arguments that live outside the IO tuning dict: decoded and GPU pools.

        Args:
            engine: `"audio"`, `"patches"`, `"video"` or `"image"`; other engines get none."""
        if engine == "patches" and self.pools.gpu_pool_mb:
            return {"decoded_pool_mb": int(self.pools.gpu_pool_mb)}
        if engine in ("audio", "patches") and self.pools.decoded_pool_mb is not None:
            return {"decoded_pool_mb": int(self.pools.decoded_pool_mb)}
        if engine == "video" and self.video.gpu_pool_mb is not None:
            return {"gpu_pool_mb": int(self.video.gpu_pool_mb)}
        if engine == "image" and self.image.gpu_pool_mb is not None:
            return {"gpu_pool_mb": int(self.image.gpu_pool_mb)}
        return {}

    def as_kw(self) -> dict[str, int | float | bool | str]:
        """Return the engines' `tuning` argument: IO knobs by the engines' names, sizes in bytes."""

        def b(v: float | None) -> int | None:
            return None if v is None else int(v * _MB)

        io, im, te, vi = self.io, self.image, self.tensor, self.video
        kw: dict[str, int | float | bool | str | None] = dict(
            io_threads=io.io_threads,
            part_size=b(io.part_mb),
            chunk=b(te.chunk_mb),
            local_staged=b(te.local_staged_mb),
            remote_staged=b(te.remote_staged_mb),
            local_window=te.local_window,
            remote_window=te.remote_window,
            tensor_pinned=b(te.pinned_mb),
            gpu_pool=b(self.pools.gpu_pool_mb),
            inline_first=io.inline_first,
            max_inflight_bytes=b(io.max_inflight_mb),
            coalesce_gap=None if io.coalesce_kb is None else int(io.coalesce_kb * 1024),
            staging_buffers=im.staging_buffers,
            decode_chunk=im.decode_chunk,
            hw_jpeg_batch=im.hw_jpeg_batch,
            hw_jpeg_workers=im.hw_jpeg_workers,
            gpu_huffman_px=im.gpu_huffman_px,
            read_arena=b(io.read_arena_mb),
            cpu_decode_nice=vi.cpu_decode_nice,
            hybrid_extra_mb=vi.hybrid_extra_mb,
            cache=b(io.cache_mb),
            cache_store=None if io.cache_store is None else io.cache_store.value,
            cache_dir=None if io.cache_dir is None else os.path.expanduser(io.cache_dir),
            cache_prefetch=io.cache_prefetch,
        )
        if io.retry is not None:
            kw |= {f"retry_{k}": float(v) for k, v in asdict(io.retry).items()}
        return {k: v for k, v in kw.items() if v is not None}

    def save(self, json_path: str | os.PathLike[str], note: str | None = None) -> str:
        """Write the settings to a JSON file. Settings left at their defaults are not written.

        Args:
            json_path: The file. `~` is expanded, and missing directories are created.
            note: A note to store with them, such as the machine they were measured on.

        Returns:
            The path written."""
        nested: dict[str, Any] = {}
        for knob, v in self.set().items():
            *keys, last = knob.split(".")
            d = nested
            for k in keys:
                d = d.setdefault(k, {})
            d[last] = v.value if isinstance(v, Option) else v
        json_path = os.path.expanduser(json_path)
        os.makedirs(os.path.dirname(os.path.abspath(json_path)), exist_ok=True)
        with open(json_path, "w") as f:
            json.dump({"tuning": nested, "note": note}, f, indent=1)
        return json_path

    @staticmethod
    def load(json_path: str | os.PathLike[str]) -> Tuning:
        """Read settings written by [`save`][forebay.Tuning.save].

        Args:
            json_path: The file. `~` is expanded.

        Returns:
            The settings.

        Raises:
            ValueError: The file contains a setting that forebay does not have."""
        with open(os.path.expanduser(json_path)) as f:
            d = json.load(f)
        d = d.get("tuning", d)
        unknown = set(d) - set(SECTIONS) - {"text"}
        if unknown:
            raise ValueError(f"{json_path}: unknown tuning sections {sorted(unknown)}")
        kw: dict[str, Any] = {}
        for name, cls in SECTIONS.items():
            if name in d:
                bad = set(d[name]) - {f.name for f in fields(cast(Any, cls))}
                if bad:
                    raise ValueError(f"{json_path}: unknown keys {sorted(bad)} in section {name!r}")
                kw[name] = cls(
                    **{
                        k: _ENUMS[name, k](v)
                        if (name, k) in _ENUMS
                        else Retry(**v)
                        if (name, k) == ("io", "retry")
                        else v
                        for k, v in d[name].items()
                    }
                )
        if "text" in d:
            kw["text"] = {k: Text(**v) for k, v in d["text"].items()}
        return Tuning(**kw)

    def __str__(self) -> str:
        s = self.set()
        return (
            "Tuning(" + ", ".join(f"{k}={v}" for k, v in s.items()) + ")"
            if s
            else "Tuning(defaults)"
        )


@dataclass(frozen=True)
class Trial:
    """One knob value that `forebay.tune` measured.

    Args:
        knob: The knob varied, by dotted name (`"loader.threads"`).
        value: The value tried.
        rate: Median rate over the runs (samples/s). For a run that stopped after its first second,
            an estimate from that second.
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
    """What [`forebay.tune`][forebay.tune] measured.

    Args:
        tuning: The best settings found.
        baseline: The rate with the settings it started from.
        best: The rate with `tuning`.
        unit: The unit of the rates.
        trials: Every value that was tried, with its rate and memory use.
        gbps: The data delivered to the GPU by each tuning tried, in GB/s.
        ram_budget_gb: The host memory that a trial was allowed to add, in GB.
        notes: Suggestions that `tune` does not measure, such as a cache for a remote dataset."""

    tuning: Tuning
    baseline: float
    best: float
    unit: str
    trials: list[Trial] = field(default_factory=list)
    gbps: dict[str, float] = field(default_factory=dict)
    ram_budget_gb: float = 0.0
    notes: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        """Return the report as text: the change in rate, the tuning, and one line per trial."""
        lines = [
            f"tune: {self.baseline:.1f} -> {self.best:.1f} {self.unit} "
            f"({100 * (self.best / max(self.baseline, 1e-9) - 1):+.0f}%), {self.tuning} "
            f"(RAM budget {self.ram_budget_gb:.1f} GB per trial)"
        ]
        for t in self.trials:
            if t.rejected:
                lines.append(f"  {t.knob}={t.value}: {t.rejected}")
                continue
            lines.append(
                f"  {t.knob}={t.value}: {t.rate:.1f} {self.unit} "
                f"({', '.join(f'{r:.0f}' for r in t.runs)}), "
                f"+{t.ram_gb:.2f} GB RAM" + ("  <- kept" if t.kept else "")
            )
        lines += [f"- {n}" for n in self.notes]
        return "\n".join(lines)


def _lanes(pipe: "Pipeline") -> set[str]:
    k: set[str] = set()
    # Decode lanes take the rows lanes' knobs.
    if pipe._python is not None or pipe._bytes or pipe._decoders:
        return {"python", "windows"} if pipe._windowed() is not None else {"python"}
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


def loop_cache_cpus() -> set[int] | None:
    """The CPUs this process may use that share the calling thread's last-level cache.

    `None` when they are all it may use, or the platform cannot tell or restrict them."""
    from forebay import _forebay

    if not hasattr(os, "sched_getaffinity"):
        return None
    allowed = os.sched_getaffinity(0)
    near = allowed & set(_forebay.cache_domain_cpus())
    return near if near and near != allowed else None


def _raw_tensor_bytes(pipe: "Pipeline") -> int | None:
    """Every row's bytes in the pipeline's tensor columns (`None`: one is compressed)."""
    import numpy as np

    from forebay.options import Codec, DType

    codecs = pipe._tensor_codecs(t[0] for t in pipe._tensors)
    if any(c is Codec.FBZC for c in codecs.values()):
        return None
    row = sum(
        (2 if d is DType.BFLOAT16 else np.dtype(d.value).itemsize)
        * math.prod(max(int(n), 0) for n in shape)
        for _, d, shape, _, _ in pipe._tensors
    )
    try:
        return row * len(cast("Dataset", pipe.plan.dataset))
    except (OSError, RuntimeError, TypeError, ValueError):
        return None


def _pool_grid(pipe: "Pipeline", lanes: set[str]) -> dict[str, list[Any]]:
    """The pools worth trying.

    Volumes' chunks where they are decompressed, tensors that all fit in GPU memory, or audio."""
    from forebay import _nvcomp_path

    set_already = pipe._tuning.pools if pipe._tuning is not None else Pools()
    if pipe._patches is not None and not set_already.decoded_pool_mb:
        on_gpu = pipe._device is not None and pipe._patches.decompress is not On.CPU
        if on_gpu and _nvcomp_path() is not None:
            return {"pools.gpu_pool_mb": [1024, 4096]}
    if "tensor" in lanes and pipe._device is not None and pipe.plan._window is None:
        need = _raw_tensor_bytes(pipe)
        # (the least that holds them: a smaller pool is left off)
        if need is not None and need <= 4096 * _MB:
            return {"pools.gpu_pool_mb": [max(1, -(-need // _MB))]}
    if lanes & {"patches", "audio"} and not set_already.gpu_pool_mb:
        return {"pools.decoded_pool_mb": [1024, 4096]}
    return {}


def default_grid(pipe: "Pipeline") -> dict[str, list[Any]]:
    """Return the knobs worth sweeping for `pipe`'s engines and source, in sweep order.

    Args:
        pipe: The pipeline to tune.

    Returns:
        Dotted knob name (`"loader.threads"`) to the ascending values to try. Remote sources get
        remote knobs (`tensor.remote_staged_mb`, `tensor.remote_window`, `io.io_limit`), local ones
        local knobs."""
    lanes = _lanes(pipe)
    uri = pipe.plan.dataset._root
    remote = "://" in uri and not uri.startswith("file://")
    g: dict[str, list[Any]] = {}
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
    g |= _pool_grid(pipe, lanes)
    if lanes & {"image", "patches", "audio"}:
        # (A100 box: as-is peaked at 3/4 of the cores, a primed dataset at all of them)
        g["loader.threads"] = sorted({max(2, c // 2), max(2, 3 * c // 4), c, 3 * c // 2})
    if "image" in lanes:
        g["image.staging_buffers"] = [2, 3, 4, 6, 8]
        g["image.decode_chunk"] = [1, 4, 8, 16]
        assert pipe._image is not None
        if pipe._image.jpeg == On.HARDWARE:
            g["image.hw_jpeg_batch"] = [16, 32, 64, 128]
            g["image.hw_jpeg_workers"] = [1, 2, 3, 4]
        if pipe._image.jpeg == On.GPU:
            g["image.gpu_huffman_px"] = [250_000, 1_000_000, 4_000_000]
    if "video" in lanes and pipe._video is not None:
        decode = pipe._video_decode(pipe._video)[0]
        if decode is not VideoDecode.CPU:
            # One per NVDEC engine and then some: the A100 has 5.
            g["video.sessions"] = [
                2,
                3,
                5,
                8,
            ]
        if decode is not VideoDecode.NVDEC:
            counts = {max(1, c // 4), max(1, c // 2), max(1, 2 * c // 3), max(1, 5 * c // 6)}
            # Hybrid decode leaves some cores to the NVDEC sessions.
            g["video.cpu_decoders"] = sorted(counts | {c} if decode is VideoDecode.CPU else counts)
            # Hybrid CPU workers gain from look-ahead (64: +7%) and output budget (2 GiB: +15%).
            g["loader.lookahead"] = [16, 32, 64, 128]
            # A CPU pipeline has no hybrid output batches.
            if pipe._device is not None:
                g["video.hybrid_extra_mb"] = [512, 1024, 2048]
    # (decoding needs every core; these engines mostly move bytes)
    if lanes <= {"tensor"} and loop_cache_cpus() is not None:
        g["loader.placement"] = [Placement.ANYWHERE, Placement.LOOP_CACHE]
    for out in pipe._text_outputs():
        g[f"text.{out}.workers"] = [0, 1, 2, 4]
    # Remote stores are latency-bound: requests in flight and read-ahead are the levers.
    g.setdefault("loader.lookahead", [4, 8, 16, 32] if remote else [2, 4, 8])
    if remote:
        g["io.io_limit"] = [16, 32, 64, 128]
    g["io.io_threads"] = [1, 2, 4, 6, 8]
    g["io.part_mb"] = [1, 2, 8, 32]
    if not remote:
        # (Inline page-cache reads: within noise on a 6-core Ryzen, so measured per machine.)
        g["io.inline_first"] = [False, True]
    return g


def _nbytes(b: Any, lib: "Library") -> int:
    """Device bytes of the arrays in batch `b` (lib: the pipeline's forebay._arrays.Library)."""
    if lib.is_array(b):
        return lib.device_nbytes(b)
    if isinstance(b, dict):
        return sum(_nbytes(v, lib) for v in b.values())
    if isinstance(b, (list, tuple)):
        return sum(_nbytes(v, lib) for v in b)
    return 0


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


#: `measure` takes a run's early rate after this many seconds and batches.
_EARLY_S, _EARLY_BATCHES = 1.0, 10


def measure(
    pipe: "Pipeline",
    tuning: Tuning | None,
    batches: int = 100,
    warmup: int = 10,
    min_seconds: float = 3.0,
    ram_limit: int | None = None,
    usage: dict[str, float] | None = None,
    early_to_beat: float | None = None,
) -> tuple[float, float]:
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
        usage: If given, `usage["ram_gb"]` is set to the RAM the run added at peak,
            `usage["early"]` to its rate over the first second, and `usage["stopped"]` to 1 if it
            stopped there.
        early_to_beat: The run stops after its first second if its rate is below this. Compare with
            another run's `usage["early"]`: a run is slower while it starts than as a whole.

    Returns:
        `(samples/s, delivered GB/s)`.

    Raises:
        OverBudget: The run added more than `ram_limit` of host RAM.
    """
    p = pipe.tuned(tuning) if tuning is not None else pipe
    lib = p._lib
    t0: float | None = None
    n, nb = 0, 0
    early: float | None = None
    stopped = False
    watch = _RamWatch(ram_limit)
    it = p.steps()
    try:
        for i, (_, b) in enumerate(it):
            if watch.over.is_set():
                # `over` is only set past a limit.
                assert ram_limit is not None
                raise errors.OverBudget(f"added more than {ram_limit / 1e9:.1f} GB of host RAM")
            if i == warmup:
                lib.synchronize()
                t0, n, nb = time.perf_counter(), 0, 0
            elif early is None and t0 is not None and i >= warmup + _EARLY_BATCHES:
                dt = time.perf_counter() - t0
                if dt >= _EARLY_S:
                    early = n / dt
                    if early_to_beat is not None and early < early_to_beat:
                        stopped = True
                        break
            n += pipe.plan.local_batch_size
            nb += _nbytes(b, lib)
            if (
                i >= warmup + batches - 1
                and t0 is not None
                and time.perf_counter() - t0 >= min_seconds
            ):
                break
        lib.synchronize()
        assert t0 is not None, "fewer batches than the warmup"
        dt = time.perf_counter() - t0
    finally:
        # Close the iterator first, or its lanes live into the next trial; sample before closing.
        watch.sample()
        it.close()
        del it, p
        b = None
        gc.collect()
        lib.release_cache()
        ram = watch.stop()
        if usage is not None:
            usage["ram_gb"], usage["stopped"] = ram, float(stopped)
            if early is not None:
                usage["early"] = early
    # A short run can finish between samples.
    if ram_limit is not None and ram * 1e9 > ram_limit:
        raise errors.OverBudget(f"added {ram:.2f} GB of host RAM (budget {ram_limit / 1e9:.1f} GB)")
    return n / dt, nb / dt / 1e9


class _Run(NamedTuple):
    """One run of `tune`; `early` is the rate of its first second, where it may have stopped."""

    rate: float
    gbps: float
    ram_gb: float
    early: float | None
    stopped: bool


def _out_of_memory(e: BaseException) -> bool:
    return "OUT_OF_MEMORY" in str(e) or "out of memory" in str(e)


def tune(
    pipe: "Pipeline",
    grid: Mapping[str, Sequence[float]] | None = None,
    start: Tuning | None = None,
    batches: int = 100,
    warmup: int = 10,
    repeats: int = 2,
    min_gain: float = 0.03,
    min_seconds: float = 3.0,
    ram_budget_gb: float | None = None,
) -> TuneReport:
    """Find the fastest settings for a pipeline on this machine, by measuring them.

    ```python
    report = forebay.tune(pipe.to_torch("cuda:0"))
    print(report)
    report.tuning.save("tuning.json")
    ```

    It changes one setting at a time and runs the pipeline with each value. A value is kept only if
    it is clearly faster. A value that uses too much memory is rejected, along with the larger ones.
    Most values make no difference. Their run stops after about a second and is not repeated.

    Tune the pipeline as it will run, with its output method, because the best settings for a GPU
    and a CPU differ. If training reads from the page cache, warm the cache first. See
    [Tuning](../concepts/tuning.md).

    Args:
        pipe: The pipeline.
        grid: The values to try for each setting, such as `{"loader.threads": [4, 8, 12]}`. `None`
            chooses them for this pipeline.
        start: The settings to start from. `None` uses the pipeline's own.
        batches: The fewest batches per run.
        warmup: The batches before the clock starts.
        repeats: The runs per value that looks faster. The median counts.
        min_gain: How much faster a value must be to be kept, as a fraction.
        min_seconds: The shortest run, in seconds, unless it stops early.
        ram_budget_gb: The most host memory that a trial may add, in GB. `None` allows a quarter of
            what is free.

    Returns:
        The report. Its `tuning` holds the best settings.

    Raises:
        TypeError: `pipe` is not a `Pipeline`.
        RuntimeError: A run failed for another reason than a full GPU."""
    if not hasattr(pipe, "tuned"):
        raise TypeError(f"forebay.tune(pipe): a forebay.Pipeline, not {type(pipe).__name__}")
    if getattr(pipe, "_device", None) is None and not getattr(pipe, "_devices", ()):
        from forebay.capabilities import gpu_available

        if gpu_available():
            import warnings

            warnings.warn(
                "forebay.tune: this pipeline has no output device, so the CPU path is measured. "
                "If it will run on a GPU, tune it as it runs: forebay.tune(pipe.to_torch('cuda')); "
                "the two paths "
                "size decode workers and look-ahead differently",
                stacklevel=2,
            )
    grid = grid or default_grid(pipe)
    cur = start or (pipe._tuning if pipe._tuning is not None else Tuning())
    budget = int((ram_budget_gb * 1e9) if ram_budget_gb is not None else available_ram_bytes() / 4)

    def run(t: Tuning, limit: int | None, early: float | None = None) -> _Run:
        u: dict[str, float] = {}
        rate, gbps = measure(
            pipe, t, batches, warmup, min_seconds, ram_limit=limit, usage=u, early_to_beat=early
        )
        return _Run(rate, gbps, u["ram_gb"], u.get("early"), bool(u.get("stopped")))

    # The budget is for the trials: the loop already runs with `cur`.
    best_runs = [run(cur, None) for _ in range(repeats)]
    base = statistics.median(r.rate for r in best_runs)
    gb = statistics.median(r.gbps for r in best_runs)
    rep = TuneReport(cur, base, base, "samples/s", gbps={str(cur): gb}, ram_budget_gb=budget / 1e9)
    best = base
    for knob, values in grid.items():
        for v in values:
            if cur.get(knob) == v:
                continue
            t = cur.with_knob(knob, v)
            try:
                # A value must be faster than the best by half of `min_gain` to go on.
                hopeful = 1 + min_gain / 2
                early = [r.early for r in best_runs if r.early is not None]
                runs = [run(t, budget, min(early) * hopeful if early else None)]
                if not runs[0].stopped and runs[0].rate > best * hopeful:
                    runs += [run(t, budget) for _ in range(repeats - 1)]
            except errors.OverBudget as e:
                gc.collect()
                rep.trials.append(Trial(knob, v, 0.0, (), False, budget / 1e9, f"stopped: {e}"))
                # Larger values of this knob hold more.
                break
            except RuntimeError as e:
                # A value this GPU cannot hold is not a candidate.
                if not _out_of_memory(e):
                    raise
                gc.collect()
                rep.trials.append(Trial(knob, v, 0.0, (), False, 0.0, "out of GPU memory"))
                continue
            m = statistics.median(r.rate for r in runs)
            if runs[0].stopped and runs[0].early is not None:
                # Compare first seconds: every run starts slower than it goes on.
                m = best * runs[0].early / statistics.median(early)
            rep.gbps[str(t)] = statistics.median(r.gbps for r in runs)
            kept = m > best * (1 + min_gain)
            if kept and repeats > 1:
                # The machine may have sped up since `cur` was measured: compare them again.
                best = max(best, run(cur, None).rate)
                kept = m > best * (1 + min_gain)
            rep.trials.append(
                Trial(knob, v, m, tuple(r.rate for r in runs), kept, max(r.ram_gb for r in runs))
            )
            if kept:
                cur, best, best_runs = t, m, runs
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
