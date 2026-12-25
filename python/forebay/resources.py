"""What a pipeline will hold while it trains, worked out before it starts: `Pipeline.resources()`.

    rep = pipe.resources()  # no reads beyond the manifest
    print(rep)  # each allocation, the totals by place, and what to change when short
    rep.total(forebay.resources.Place.PINNED)

Each engine reports its allocations as it sizes them (the same code), so the numbers are what the
engine takes, not a separate estimate. NVDEC's own decode surfaces and the decode threads' scratch
are not counted: the driver and the images size them.
"""

from __future__ import annotations

import math
import os
import shutil
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from forebay.host import available_ram_bytes
from forebay.options import CacheStore

if TYPE_CHECKING:
    from forebay import Pipeline

_MB = 1 << 20


class Place(Enum):
    """Where an allocation lives."""

    HOST = "host"
    """Pageable host memory."""
    PINNED = "pinned"
    """Pinned (page-locked) host memory.

    The kernel never swaps it, and a cgroup counts it in full."""
    GPU = "gpu"
    """GPU memory."""
    DISK = "disk"
    """Local disk."""


@dataclass(frozen=True)
class Use:
    """One allocation of a pipeline.

    Args:
        engine: The engine that holds it (`"image"`, `"tensor"`, `"tokens"`, ..., or `"cache"`).
            Each image column of a pipeline with several has an engine of its own,
            `"image <column>"`.
        what: What it holds.
        place: Where it lives.
        bytes: Its size.
        up_front: Taken when the pipeline starts iterating; else it grows on demand up to `bytes`.
        knob: The setting that sizes it.
    """

    engine: str
    what: str
    place: Place
    bytes: int
    up_front: bool
    knob: str


@dataclass(frozen=True)
class CacheModel:
    """The cache of a remote dataset, as the plan uses it.

    Args:
        mb: Its size in MiB (`forebay.tuning.IO(cache_mb=)`); for a suggestion, the size suggested.
        store: Where it keeps the items.
        share: The share of each later epoch's reads it serves: the cache over the bytes the plan
            reads per epoch, at most 1 (the plan keeps the items read soonest, so a cache of half
            the epoch serves about half of it).
        suggested: Whether the pipeline has no cache and this one is a suggestion.
    """

    mb: float
    store: CacheStore
    share: float
    suggested: bool


@dataclass(frozen=True)
class Resources:
    """What a pipeline will hold while it trains (`Pipeline.resources()`).

    Args:
        uses: Each allocation.
        available: What the machine has free, by place (None: unknown). Host is the RAM the
            process may still use (cgroup limits included); GPU is the device's free memory when
            torch has initialised CUDA, else its total; disk is the free space where the cache's
            files go.
        epoch_bytes: The bytes the plan reads per epoch on this rank (None: unknown).
        remote: Whether the dataset is on a remote store.
        cache: The cache in use, or the one suggested for a remote dataset without one.
        notes: What to change when a place is short, and the trade-offs that apply.
    """

    uses: tuple[Use, ...]
    available: Mapping[Place, int | None]
    epoch_bytes: int | None
    remote: bool
    cache: CacheModel | None
    notes: tuple[str, ...] = field(default=())

    def total(self, place: Place) -> int:
        """Return the bytes the pipeline holds in `place`, at most.

        Args:
            place: Where."""
        return sum(u.bytes for u in self.uses if u.place is place)

    def host_total(self) -> int:
        """Return the host memory the pipeline holds, pageable and pinned."""
        return self.total(Place.HOST) + self.total(Place.PINNED)

    def __str__(self) -> str:
        """Return the report as text.

        One line per allocation, the totals against what is free, and the notes."""
        lines = ["resources (at most, while training):"]
        w = max((len(f"{u.engine} {u.what}") for u in self.uses), default=10)
        for u in self.uses:
            when = "up front" if u.up_front else "grows to"
            lines.append(
                f"  {f'{u.engine} {u.what}':<{w}}  {u.place.value:<6} {size_of(u.bytes):>9}  "
                f"{when:<8}  ({u.knob})"
            )
        lines.append("totals:")
        host = self.host_total()
        lines.append(
            f"  host   {size_of(host):>9} (of which pinned {size_of(self.total(Place.PINNED))})"
            + _of(self.available.get(Place.HOST), "available")
        )
        if self.total(Place.GPU):
            lines.append(
                f"  gpu    {size_of(self.total(Place.GPU)):>9}"
                + _of(self.available.get(Place.GPU), "on the GPU")
                + " (the model's own memory comes on top)"
            )
        if self.total(Place.DISK):
            lines.append(
                f"  disk   {size_of(self.total(Place.DISK)):>9}"
                + _of(self.available.get(Place.DISK), "free")
            )
        if self.epoch_bytes is not None:
            lines.append(
                f"reads per epoch: {size_of(self.epoch_bytes)}"
                + (" from a remote store" if self.remote else "")
            )
        lines += [f"- {n}" for n in self.notes]
        return "\n".join(lines)

    def as_dict(self) -> dict[str, Any]:
        """Return the report as plain values (for JSON)."""
        return {
            "uses": [{**u.__dict__, "place": u.place.value} for u in self.uses],
            "available": {p.value: v for p, v in self.available.items()},
            "epoch_bytes": self.epoch_bytes,
            "remote": self.remote,
            "cache": None
            if self.cache is None
            else {**self.cache.__dict__, "store": self.cache.store.value},
            "notes": list(self.notes),
        }


def size_of(b: float) -> str:
    """`b` bytes, in MB or GB."""
    return f"{b / 1e9:.2f} GB" if b >= 1e9 else f"{b / 1e6:.0f} MB"


def _of(avail: int | None, what: str) -> str:
    return "" if avail is None else f" of {size_of(avail)} {what}"


def _lane_planners(pipe: Pipeline) -> list[tuple[str, Any]]:
    """Each engine of `pipe` with its planner (built as `Pipeline._planner` does, no reads)."""
    from dataclasses import replace

    from forebay import _forebay, _routing

    out: list[tuple[str, Any]] = []
    if pipe._python is not None:
        from forebay.python_stage import row_source

        # (a Zarr array's windows are rows without files)
        out.append(("python", row_source(pipe, read_blobs=pipe._windowed() is None)))
    for d in pipe._decoders:
        from forebay.python_stage import row_source

        name = "decoder" if len(pipe._decoders) == 1 else f"decoder {d.name}"
        out.append((name, row_source(replace(pipe, _python=None, _decoders=(d,), _bytes=()))))
    if pipe._bytes:
        from forebay.python_stage import row_source

        out.append(("raw_bytes", row_source(replace(pipe, _python=None, _decoders=()))))
    if pipe._patches is not None:
        pa, pkw = pipe._patch_args()
        out.append(("patches", _forebay.PatchPlanner(*pa, **pkw)))
    # (the box engine cuts the chunked arrays)
    rows = {
        c for s in _routing.sources(pipe) if s.content is _routing.Content.TENSOR for c in s.columns
    }
    if rows:
        sub = replace(pipe, _tensors=tuple(t for t in pipe._tensors if t[0] in rows))
        ta, tkw = sub._tensor_args()
        out.append(("tensor", _forebay.TensorPlanner(*ta, **tkw)))
    if pipe._video is not None:
        va, vkw = pipe._video_args()
        out.append(("video", _forebay.VideoPlanner(*va, **vkw)))
    if pipe._audio is not None:
        aa, akw = pipe._audio_args()
        out.append(("audio", _forebay.AudioPlanner(*aa, **akw)))
    if pipe._tokens is not None:
        ka, kkw = pipe._token_args()
        out.append(("tokens", _forebay.TokenPlanner(*ka, **kkw, plan=pipe._shared_token_plan())))
    images = ([pipe._image] if pipe._image is not None else []) + list(pipe._more_images)
    # Each image column is its own lane, arena and staging.
    columns = list(dict.fromkeys(im.column for im in images))
    for column in columns:
        im, *more = (m for m in images if m.column == column)
        sub = replace(pipe, _image=im, _more_images=tuple(more))
        ia, ikw = sub._image_args(gpu=False)
        ikw.update(sub._image_pool_kw())
        out.append(
            (
                "image" if len(columns) == 1 else f"image {column}",
                _forebay.ImagePlanner(*ia, **ikw),
            )
        )
    return out


def _gpu_available(device: int | None) -> int | None:
    """The device's free memory when torch has initialised CUDA, else its total (None: no GPU)."""
    if device is None:
        return None
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_initialized():
        return int(torch.cuda.mem_get_info(device)[0])
    from forebay.capabilities import capabilities

    gpus = [g for g in capabilities().gpus if g.index == device]
    return int(gpus[0].memory_gb * 1e9) if gpus else None


def cache_dir(pipe: Pipeline) -> str:
    """The directory a cache on disk of `pipe` uses (the tuning's, else `~/.cache/forebay/data`)."""
    io = pipe._tuning.io if pipe._tuning is not None else None
    d = io.cache_dir if io is not None and io.cache_dir else "~/.cache/forebay/data"
    return os.path.expanduser(d)


def _disk_free(path: str) -> int | None:
    p = path
    while p and not os.path.exists(p):
        p = os.path.dirname(p)
    try:
        return shutil.disk_usage(p or ".").free
    except OSError:
        return None


def epoch_bytes(pipe: Pipeline, steps: int = 64) -> int | None:
    """The bytes `pipe`'s plan reads per epoch on this rank, from its first `steps` steps.

    None: unknown.

    Args:
        pipe: The pipeline.
        steps: Steps of the plan measured; the epoch is scaled from them."""
    if pipe._video is not None:
        return pipe._data_bytes()
    try:
        per_epoch = pipe._steps(0)
        view = pipe._view(steps=min(steps, max(per_epoch, 1)))
    except Exception:  # noqa: BLE001
        # A plan view this pipeline cannot make: unknown.
        return None
    b = view.steps.get("bytes")
    if b is None or len(b) == 0:
        return None
    return int(float(b.sum()) / len(b) * per_epoch)


def suggest_cache(
    pipe: Pipeline, per_epoch: int | None, host_left: int | None
) -> CacheModel | None:
    """The cache a remote `pipe` without one could use.

    The epoch's bytes (or what fits) in the store that has room: disk when its free space holds the
    epoch (GPU_DIRECT for a tensor engine on a GPU), else RAM when the host has room for it beside
    the pipeline, else as much disk as is free. None: a local dataset, or nothing to size by.

    Args:
        pipe: The pipeline.
        per_epoch: The bytes its plan reads per epoch.
        host_left: Host RAM free beside the pipeline's own memory."""
    if per_epoch is None or per_epoch <= 0:
        return None
    need = math.ceil(per_epoch * 1.05 / _MB)
    disk = _disk_free(cache_dir(pipe))
    gpu_tensor = bool(pipe._tensors) and pipe._device is not None
    if disk is not None and disk // _MB >= need * 1.1:
        return CacheModel(need, CacheStore.GPU_DIRECT if gpu_tensor else CacheStore.DISK, 1.0, True)
    if host_left is not None and host_left // _MB >= need * 1.5:
        return CacheModel(need, CacheStore.RAM, 1.0, True)
    if disk is not None and disk > 0:
        mb = int(disk // _MB * 0.8)
        return CacheModel(mb, CacheStore.DISK, min(1.0, mb * _MB / per_epoch), True)
    return None


def cache_note(c: CacheModel) -> str:
    """The suggestion for cache `c`, as a sentence with the setting to pass."""
    return (
        f"each epoch fetches the dataset from the remote store again: a cache of {c.mb:,} MiB "
        f"(forebay.Tuning(io=forebay.tuning.IO(cache_mb={c.mb}, cache_store={c.store!r}))) "
        f"would serve about {100 * c.share:.0f}% of each later epoch locally, and fetch the coming "
        "items into it while the store is idle; it never changes the batches"
    )


def is_remote(pipe: Pipeline) -> bool:
    """Whether `pipe` reads a dataset on a remote store (s3://, http(s)://)."""
    from forebay._paths import location

    uri = pipe.plan.dataset._root
    loc = location(uri) if uri else ""
    return "://" in loc and not loc.startswith("file://")


def resources(pipe: Pipeline) -> Resources:
    """What `pipe` will hold while it trains; see `Pipeline.resources`."""
    from dataclasses import replace

    # (the lanes are given more output buffers when batches are gathered ahead on helper threads)
    pipe = replace(pipe, _max_batches_out=pipe._lanes_max_batches_out())
    uses: list[Use] = []
    for lane, planner in _lane_planners(pipe):
        for u in planner.footprint():
            uses.append(
                Use(
                    lane,
                    u["what"],
                    Place(u["place"]),
                    int(u["bytes"]),
                    bool(u["up_front"]),
                    u["knob"],
                )
            )
    remote = is_remote(pipe)
    # Fields alone read no blob: nothing to cache.
    reads = pipe._has_lane()
    io = pipe._tuning.io if pipe._tuning is not None else None
    cache_mb = float(io.cache_mb or 0) if io is not None and reads else 0.0
    store = (io.cache_store if io is not None else None) or CacheStore.DISK
    if remote and cache_mb > 0:
        uses.append(
            Use(
                "cache",
                f"items of the dataset ({store!r})",
                Place.HOST if store is CacheStore.RAM else Place.DISK,
                int(cache_mb * _MB),
                False,
                "io.cache_mb",
            )
        )
    available = {
        Place.HOST: available_ram_bytes(),
        Place.PINNED: None,
        Place.GPU: _gpu_available(pipe._device),
        Place.DISK: _disk_free(cache_dir(pipe)) if remote else None,
    }
    per_epoch = epoch_bytes(pipe)
    rep = Resources(tuple(uses), available, per_epoch, remote, None)
    host, host_avail = rep.host_total(), available[Place.HOST]
    notes: list[str] = []
    if pipe._windowed() is not None:
        notes.append("the buffers that read the Zarr array's windows are not counted")

    def biggest(places: tuple[Place, ...]) -> str:
        top = sorted((u for u in uses if u.place in places), key=lambda u: -u.bytes)[:3]
        return "; ".join(f"{u.engine} {u.what} {size_of(u.bytes)} ({u.knob})" for u in top)

    if host_avail is not None and host > 0.9 * host_avail:
        notes.append(
            f"host memory is short: the pipeline holds up to {size_of(host)} of the "
            f"{size_of(host_avail)} the process may still use, before the model and the "
            "interpreter. The largest: "
            f"{biggest((Place.HOST, Place.PINNED))}. Lower those settings, or loader.lookahead and "
            "loader.max_batches_out"
        )
    pinned = rep.total(Place.PINNED)
    if pinned > 0 and host_avail is not None and pinned > 0.25 * host_avail:
        notes.append(
            f"{size_of(pinned)} is pinned: it cannot be swapped and counts in full against a "
            "container's limit; image.staging_buffers and the tensor arena_mb size most of it"
        )
    gpu, gpu_avail = rep.total(Place.GPU), available[Place.GPU]
    if gpu_avail is not None and gpu > 0.5 * gpu_avail:
        notes.append(
            f"GPU memory: the pipeline holds up to {size_of(gpu)} of {size_of(gpu_avail)}, "
            "before the model. "
            f"The largest: {biggest((Place.GPU,))}. Decoded pools are optional speed; "
            "output batches scale with loader.max_batches_out"
        )
    cache: CacheModel | None = None
    if remote and cache_mb > 0:
        share = 1.0 if not per_epoch else min(1.0, cache_mb * _MB / per_epoch)
        cache = CacheModel(cache_mb, store, share, False)
        notes.append(
            f"the cache serves about {100 * share:.0f}% of each later epoch locally"
            + (
                ""
                if share >= 1
                else f"; {math.ceil((per_epoch or 0) * 1.05 / _MB):,} MiB would hold all of it"
            )
        )
        free = available[Place.DISK]
        if store is not CacheStore.RAM and free is not None and cache_mb * _MB > free:
            notes.append(
                f"the cache's {cache_mb:,.0f} MiB is more than the {size_of(free)} free in "
                f"{cache_dir(pipe)}"
            )
    elif remote and reads:
        left = None if host_avail is None else host_avail - host
        cache = suggest_cache(pipe, per_epoch, left)
        if cache is not None:
            notes.append(cache_note(cache))
    elif reads and per_epoch is not None and host_avail is not None:
        left = host_avail - host
        if per_epoch <= 0.8 * left:
            notes.append(
                f"the epoch's {size_of(per_epoch)} fits in the page cache beside the pipeline: "
                "epochs after the first read from memory"
            )
        else:
            notes.append(
                f"the epoch's {size_of(per_epoch)} does not fit in the {size_of(max(left, 0))} "
                "of RAM left beside the pipeline: every epoch reads from the disk. "
                "A primed copy at the training size (forebay.priming) is often small enough to fit"
            )
    return Resources(tuple(uses), available, per_epoch, remote, cache, tuple(notes))


def _up_front(pipe: Pipeline) -> list[Use]:
    """The page-locked buffers `pipe`'s engines allocate as they start."""
    from dataclasses import replace

    pipe = replace(pipe, _max_batches_out=pipe._lanes_max_batches_out())
    return [
        Use(lane, u["what"], Place.PINNED, int(u["bytes"]), True, u["knob"])
        for lane, planner in _lane_planners(pipe)
        for u in planner.footprint()
        if u["up_front"] and Place(u["place"]) is Place.PINNED
    ]


def refuse_short(pipe: Pipeline) -> None:
    """Refuse to start `pipe` when its page-locked buffers are larger than the free host memory.

    They cannot be swapped out: allocating them would have the kernel kill the process.

    Raises:
        MemoryError: They do not fit."""
    uses = _up_front(pipe)
    need = sum(u.bytes for u in uses)
    if not need or need <= (free := available_ram_bytes()):
        return
    big = max(uses, key=lambda u: u.bytes)
    raise MemoryError(
        f"forebay: this pipeline needs {size_of(need)} of page-locked host memory to start, and "
        f"{size_of(free)} is free. The largest part is the {big.engine} {big.what}, "
        f"{size_of(big.bytes)} ({big.knob}). Use a smaller batch or image, or lower that setting; "
        "print(pipe.resources()) lists every buffer"
    )


def gpu_note(pipe: Pipeline) -> str:
    """What `pipe` holds on the GPU, for the error of an allocation that failed there."""
    rep = resources(pipe)
    uses = sorted((u for u in rep.uses if u.place is Place.GPU), key=lambda u: -u.bytes)
    free = rep.available[Place.GPU]
    parts = "; ".join(f"{u.engine} {u.what} {size_of(u.bytes)} ({u.knob})" for u in uses[:3])
    return (
        f"forebay: the GPU is out of memory. This pipeline holds up to "
        f"{size_of(rep.total(Place.GPU))} there, beside the model"
        + ("" if free is None else f", and {size_of(free)} is free now")
        + (f". The largest parts: {parts}" if parts else "")
        + ". Use a smaller batch or image, or lower those settings"
    )
