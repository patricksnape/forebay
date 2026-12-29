"""Prime a dataset view into Arrow media files laid out for how it is read.

The view is any forebay manifest: Lance, indexed files / shards / records, unions.

```python
report = forebay.prime(
    forebay.Dataset("sintel-index/"),
    "sintel-primed/",
    order=forebay.priming.ByColumn("scene"),
    transcode={
        "img1": forebay.writer.Image(forebay.Codec.FBZC),
        "img2": forebay.writer.Image(forebay.Codec.FBZC),
    },
)
report = forebay.prime(
    source,
    "s3://bucket/imnet-primed",
    order=pipe,
    endpoint=E,
    transcode={
        "image": forebay.writer.Image(
            forebay.Codec.JPEG, short_side=320, quality=90
        )
    },
    verify=64,
)
pipe = forebay.Pipeline(
    forebay.Plan(forebay.Dataset("sintel-primed/"), ...),
    forebay.Image("img1", format=forebay.ImageFormat.FBZC),
)
```

Layout: `DATASET_DIR/data/` holds the media as Arrow IPC files, rows in the order they are read
(`order`: `None` for the dataset's, `ByColumn("scene")` to group by an attribute, row
indices, or a `Pipeline`: its epoch-0 first-use order), `group_rows` rows per record batch with each
column of a batch one contiguous range. A blob several rows use (a Sintel frame two pairs share, one
flow field the clean and final passes share) is stored once, at its first use; the other uses' slots
are null. `DATASET_DIR/_forebay` is the logical manifest: the dataset's rows (in the new order)
pointing at those blobs, their scalar columns and kinds, and `source_row` (each row's row in the
original dataset: `forebay.source_rows` maps `batch["row"]` back for side tables keyed by it).
`DATASET_DIR` may be local or `s3://` (`endpoint=`).

Transcodes per column, run on a worker pool: `forebay.writer.Image(codec, short_side / max_side,
quality)` (JPEG / PNG / FBZC, downscaled to training resolution: masks nearest and lossless only;
`forebay.writer.Image(forebay.Codec.FBZC)`: exact, GPU-decodable), `forebay.writer.Video(gop,
short_side, encoder)` (H.264 with a measured GOP, see `forebay.gop`; its media index is rebuilt).
Kinds and width / height (/ fps / duration_s) scalars follow. `verify=K` decodes K sampled rows
from the source and the primed dataset and compares them (bytes for untouched columns, pixels for
lossless transcodes, PSNR for lossy ones): `report.verify`; a failure publishes nothing
(`VerifyFailed`). `dry_run=True` only returns the cost report (rows, unique blobs, bytes vs the
source, duplication)."""

from __future__ import annotations

import concurrent.futures as cf
import os
import shutil
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import IO, TYPE_CHECKING, Any, TypeAlias, TypedDict, Unpack

import numpy as np

from forebay._typing import JSON, I64, NDArray
from forebay.options import (
    VALUES,
    PrimeStore,
    Codec,
    Crop,
    On,
    DType,
    Gop,
    ImageFormat,
    Interpolation,
    Reads,
    Role,
    Shuffle,
    VideoCrop,
    check_option,
)
from forebay import _shards, _table, errors, writer
from forebay._decode import CHAT_IMAGES, CHAT_MAGIC
from forebay.keys import Meta
from forebay._offsets import Offsets
from forebay import _manifest as M
from forebay._paths import location, path_str

if TYPE_CHECKING:
    from forebay import Dataset, Pack, Pipeline, StorageWindow, _declare, _Image, _Video
    from forebay.sources import Source
    from forebay._forebay import _IngestValue
    from forebay.gop import GopReport, PerVideoReport
    from forebay.writer import Video
    from forebay.kinds import Kind
    from forebay.tradeoffs import TradeoffRow


@dataclass(frozen=True)
class ByColumn:
    """Order a primed dataset by a column, for `forebay.prime(order=)`.

    Rows with the same value are stored together, so a plan that reads them together makes few
    reads. Rows of one value keep the dataset's order.

    The values go from low to high: numbers as numbers (2 before 10), strings as strings (`"10"`
    before `"2"`), and lists by their first item, then their second, and so on. The rows without a
    value (null or NaN) come last.

    Args:
        column: The column to group by, such as `"scene"`."""

    column: str


@dataclass(frozen=True)
class Letterbox:
    """Resize an image to fit inside `resize`, then centre it on a black image of size `out`.

    Args:
        resize: The `(height, width)` to fit inside.
        out: The `(height, width)` of the result."""

    resize: tuple[int, int]
    out: tuple[int, int]

    def size(self, h: int, w: int) -> tuple[int, int]:
        """Return the stored `(h, w)` of an `h` x `w` source image.

        Sizes keep the parity of `out`, so centring offsets are whole pixels."""
        (rh, rw), (oh, ow) = self.resize, self.out
        sc = min(rw / w, rh / h)
        return (rh if rh / h <= rw / w else _parity(h * sc, oh)), (
            rw if rw / w <= rh / h else _parity(w * sc, ow)
        )


@dataclass(frozen=True)
class ShortSide:
    """Resize an image's short side to `short`, then crop the centre.

    Args:
        short: The length of the short side, in pixels.
        out: The `(height, width)` of the crop."""

    short: int
    out: tuple[int, int]

    def size(self, h: int, w: int) -> tuple[int, int]:
        """Return the stored `(h, w)` of an `h` x `w` source image.

        Sizes keep the parity of `out`, so centring offsets are whole pixels."""
        n, (oh, ow) = self.short, self.out
        sc = n / min(h, w)
        return (n if h <= w else _parity(h * sc, oh)), (n if w < h else _parity(w * sc, ow))


@dataclass(frozen=True)
class Squash:
    """Stretch an image to `resize`, then crop the centre.

    Args:
        resize: The `(height, width)` to stretch to.
        out: The `(height, width)` of the crop."""

    resize: tuple[int, int]
    out: tuple[int, int]

    def size(self, h: int, w: int) -> tuple[int, int]:
        """Return the stored `(h, w)`: `resize`, whatever the source size."""
        return self.resize


@dataclass(frozen=True)
class Whole:
    """Stretch an image to `out`, without cropping.

    Args:
        out: The `(height, width)` of the result."""

    out: tuple[int, int]

    def size(self, h: int, w: int) -> tuple[int, int]:
        """Return the stored `(h, w)`: `out`, whatever the source size."""
        return self.out


GEOMETRIES = (Letterbox, ShortSide, Squash, Whole)
Geometry: TypeAlias = Letterbox | ShortSide | Squash | Whole


EngineChange: TypeAlias = dict[str, Any]
"""Image engine fields that change when it reads a primed dataset.

`format` (`ImageFormat`) or `tensor` (the engine's output shape, `store=OUTPUT`); applied with
`dataclasses.replace`, so the values are per field."""


class PrimeKwargs(TypedDict, total=False):
    """`forebay.prime`'s keyword arguments that `prime_for` passes through."""

    columns: Sequence[str]
    group_rows: int
    file_mb: int | None
    dry_run: bool
    endpoint: str
    rows: Iterable[int]
    temp_dir: str
    workers: int
    passes: int


@dataclass
class PrimeReport:
    """What a prime wrote, or would write in a dry run.

    [`forebay.prime`][forebay.prime] and [`prime_for`][forebay.priming.prime_for] return it.

    A value that several rows share is stored once, so the report distinguishes references from
    unique values.

    Args:
        rows: The rows in the primed dataset.
        columns: The columns that were primed.
        unique_blobs: The number of unique values written.
        blob_refs: The number of references to them: rows multiplied by columns.
        source_bytes: The size of all referenced values in the source, counting shared ones each
            time.
        unique_bytes: The size of the unique values in the source.
        out_bytes: The size of the unique values as written, after re-encoding. 0 for a dry run.
        stored_bytes: The size of the files on disk. It is larger than `out_bytes`, most of all when
            small values are stored in small row groups. 0 for a dry run.
        estimated_out_bytes: A dry run's estimate of `out_bytes`. It re-encodes a sample of the
            images, and counts videos at their source size.
        estimated_stored_bytes: A dry run's estimate of `stored_bytes`.
        transcoded: How each re-encoded column was encoded.
        dataset_dir: The primed dataset's location.
        gop: For videos, the measurements behind the chosen keyframe interval.
        pipeline: From `prime_for`, the pipeline that reads the primed dataset. `None` after a dry
            run.
        notes: What was chosen, and why.
        verify: The result of checking each column against the source. `None` if `verify` was
            0."""

    rows: int
    columns: list[str]
    unique_blobs: int
    blob_refs: int
    source_bytes: int
    unique_bytes: int
    out_bytes: int = 0
    stored_bytes: int = 0
    estimated_out_bytes: int = 0
    estimated_stored_bytes: int = 0
    transcoded: dict[str, str] = field(default_factory=dict)
    dataset_dir: str | None = None
    gop: "dict[str, GopReport | PerVideoReport] | None" = None
    pipeline: "Pipeline | None" = None
    notes: list[str] = field(default_factory=list)
    verify: dict[str, dict[str, int | str | bool | float]] | None = None

    def __str__(self) -> str:
        """Return the report as text.

        It covers sharing, bytes before and after, transcodes, notes and verification."""

        def g(b: float) -> str:
            for unit, shift in (("GiB", 30), ("MiB", 20), ("KiB", 10)):
                if b >= 1 << shift:
                    return f"{b / 2**shift:.2f} {unit}"
            return f"{b:.0f} B"

        s = (
            f"prime: {self.rows} rows x {self.columns}: {self.blob_refs} blob references -> "
            f"{self.unique_blobs} unique "
            f"({self.blob_refs / max(self.unique_blobs, 1):.2f}x shared); referenced "
            f"{g(self.source_bytes)}, unique "
            f"{g(self.unique_bytes)}"
        )
        if self.out_bytes:
            s += (
                f", written {g(self.out_bytes)} "
                f"({self.out_bytes / max(self.unique_bytes, 1):.2f}x of unique)"
            )
        if self.stored_bytes:
            s += f", stored {g(self.stored_bytes)} with framing"
        if self.estimated_stored_bytes:
            s += (
                f", estimated {g(self.estimated_out_bytes)} written, "
                f"{g(self.estimated_stored_bytes)} stored "
                "with framing"
            )
        s += f"; transcoded {self.transcoded}" if self.transcoded else ""
        for x in self.notes:
            s += f"\n  {x}"
        for c, v in (self.verify or {}).items():
            extra = (
                f", PSNR mean {v['psnr_mean']:.1f} dB min {v['psnr_min']:.1f}"
                if "psnr_mean" in v
                else ""
            )
            s += (
                f"\nverify {c}: {v['rows']} rows, {v['mode']}: "
                f"{'ok' if v['ok'] else 'FAILED'}{extra}"
            )
        for c, r in (self.gop or {}).items():
            s += f"\n{c}: " + str(r)
        return s


def _sort_key(value: Any) -> tuple[Any, ...]:
    """What `ByColumn` compares for one row: a missing value is after every other."""
    if value is None or value != value:
        return (1,)
    return (0, [_sort_key(v) for v in value] if isinstance(value, list) else value)


def _order(
    rows_tbl: "_table.Table", order: "ByColumn | Sequence[int] | NDArray | None", n: int
) -> I64:
    if order is None:
        return np.arange(n)
    if isinstance(order, ByColumn):
        if order.column not in rows_tbl:
            raise ValueError(f"prime(order=): the dataset has no column {order.column!r}")
        col = _table.tolist(rows_tbl[order.column])
        # (sorted keeps the order of equal keys)
        return np.asarray(sorted(range(n), key=lambda i: _sort_key(col[i])), np.int64)
    if isinstance(order, (list, tuple, np.ndarray)):
        o = np.asarray(order, np.int64)
        if sorted(o.tolist()) != list(range(n)):
            raise ValueError("prime(order=): the list holds every row number once")
        return o
    given: object = order
    by = f"forebay.priming.ByColumn({given if isinstance(given, str) else 'column'!r})"
    raise TypeError(
        f"prime(order=): not {given!r}; pass {by}, a pipeline, a list of all row numbers, or None "
        "for the dataset's order"
    )


#: Samples per plan view while `_plan_order` walks an epoch, bounding its memory.
_ORDER_CHUNK = 1 << 20


def _plan_order(pipe: "Pipeline", n: int) -> I64:
    """Rows in the order the plan's epoch 0 reads them (first use), then the never-used ones.

    The global sequence, whichever rank asks: the plan with one rank, whose steps hold every rank's
    samples, so every rank lays out the same prime. The engine planner walks the epoch
    `_ORDER_CHUNK` samples at a time in Rust, with a bit per row for the rows already placed (patch
    and Python-stage pipelines: their plan views, with a byte per row), so memory is the order
    itself plus a chunk."""
    from dataclasses import replace

    whole = replace(pipe, plan=replace(pipe.plan, world_size=1, rank=0))
    a, b = whole._epoch_bounds(0)
    step = max(1, _ORDER_CHUNK // max(whole.plan.global_batch_size, 1))
    lanes = (
        whole._lane_subs()
        if whole._more_images or (whole._tensors and whole._image is not None)
        else []
    )
    # Several lanes plan the same rows: take the first.
    planner = (lanes[0][1] if lanes else whole)._planner()
    # In Rust: the planner's steps, a bit per row.
    if hasattr(planner, "first_use_order"):
        return np.frombuffer(planner.first_use_order(n, a, b, step), np.int64)
    seen = np.zeros(n, bool)
    parts: list[I64] = []
    for s0 in range(a, b, step):
        rows = np.asarray(whole._view(steps=min(step, b - s0), start=s0).samples["row"], np.int64)
        rows = rows[~seen[rows]]
        if len(rows):
            _, first = np.unique(rows, return_index=True)
            new = rows[np.sort(first)]
            seen[new] = True
            parts.append(new)
    parts.append(np.flatnonzero(~seen).astype(np.int64))
    return np.concatenate(parts)


def _scale(h: int, w: int, spec: "writer.Image") -> tuple[int, int]:
    s = 1.0
    if spec.short_side:
        s = min(s, spec.short_side / min(h, w))
    if spec.max_side:
        s = min(s, spec.max_side / max(h, w))
    return (h, w) if s >= 1.0 else (max(1, round(h * s)), max(1, round(w * s)))


def _parity(x: float, like: int) -> int:
    """round(x) with the parity of `like` (centring offsets (n - like) / 2 stay whole)."""
    n = int(round(x))
    if (n - like) % 2:
        n += 1 if x > n else -1
    return max(n, 1)


def _target_size(h: int, w: int, spec: "writer.Image") -> tuple[int, int]:
    """The (height, width) an image of (h, w) is stored at under `spec`."""
    return spec.geometry.size(h, w) if spec.geometry else _scale(h, w, spec)


def _resizes(spec: "writer.Image | Video") -> bool:
    """Whether a transcode can change an image's size."""
    return isinstance(spec, writer.Image) and bool(
        spec.geometry or spec.short_side or spec.max_side
    )


#: The image codecs that lose detail: priming their images as JPEG makes no lossless source lossy.
_LOSSY = (Codec.JPEG, Codec.AVIF, Codec.WEBP)
#: Coordinate followers priming resizes: float32 values per point or box.
_COORDS = {Role.POINTS: 2, Role.POINTS_INDEX: 2, Role.BOXES: 4}


def _follow_job(
    data: bytes, role: Role, follow: tuple[int, int, int, int]
) -> tuple[bytes, dict[str, int]]:
    """Resize one follower with its image: from the image's frame (width, height) to its size.

    The size is also (width, height). A mask or depth map is resampled (nearest neighbour) to the
    image's size and stored as PNG; points and boxes (float32 x, y pairs) are scaled, points of
    pixel indexes about pixel centres."""
    from forebay import _forebay

    fw, fh, sw, sh = follow
    if role in VALUES:
        out, tw, th = _forebay.transcode_image(data, True, (sw, sh), "png")
        return out, {"width": tw, "height": th}
    a = np.frombuffer(data, "<f4").astype(np.float64).reshape(-1, 2)
    s = np.asarray([sw / fw, sh / fh])
    a = (a + 0.5) * s - 0.5 if role is Role.POINTS_INDEX else a * s
    return a.astype("<f4").tobytes(), {}


def _follow_plan(
    sources: "Sequence[_declare.Source]",
    transcode: "Mapping[str, writer.Image | Video]",
    rows_tbl: "_table.Table",
    perm: I64,
    cols: Sequence[str],
    refs: Mapping[str, I64],
    n_blobs: int,
    ks: "Mapping[str, Kind]",
) -> tuple[I64 | None, dict[str, str], dict[str, Role]]:
    """Each follower blob's resize from the declared sources.

    Returns its image's frame and size, packed per blob (-1: not a follower of a resized image);
    each resized follower's image; and each declared column's role.

    Raises:
        ValueError: The resize is ambiguous: a resized column not declared an image, a follower
            given a transcode of its own, an image whose size the manifest does not record, a
            follower value shared by rows whose images resize differently, or a follower priming
            cannot resize."""
    from forebay import _declare, _forebay
    from forebay._shards import pack_follow

    decl = _declare.by_column(sources)
    for c, t in transcode.items():
        if _resizes(t) and (c not in decl or decl[c].role is not Role.IMAGE):
            if c in decl and decl[c].belongs_to is not None:
                raise ValueError(
                    f"prime: {c!r} follows {decl[c].belongs_to!r}: it takes its image's resize, "
                    "so give it no transcode of its own"
                )
            what = f"declared {decl[c].role}" if c in decl else "not declared"
            raise ValueError(
                f"prime: transcode resizes {c!r}, {what}: a resize needs its image declared, and a "
                "follower takes its image's resize "
                "(forebay.Image, forebay.Tensor(role=, belongs_to=))"
            )
    follow = np.full(n_blobs, -1, np.int64)
    follows: dict[str, str] = {}
    # Companions are copied: a resize leaves them unchanged.
    for (
        c,
        d,
    ) in decl.items():
        if (
            d.role not in _declare.FOLLOWING
            or d.belongs_to is None
            or not _resizes(transcode.get(d.belongs_to, writer.Image()))
        ):
            continue
        image = d.belongs_to
        if c in transcode:
            raise ValueError(
                f"prime: {c!r} follows {image!r}, which is resized: it takes its image's resize, "
                "so give it no transcode of its own"
            )
        if c not in cols and c in rows_tbl:
            raise ValueError(
                f"prime: {c!r} follows {image!r}, which is resized, and is a list column of the "
                "table: priming resizes followers stored as arrays. Write it as a "
                "forebay.writer.Tensor(forebay.DType.FLOAT32, (None, ...)) column, or prime "
                f"{image!r} at its stored size"
            )
        if c not in cols or image not in cols:
            raise ValueError(f"prime: {c!r} follows {image!r}: copy both columns")
        k = ks.get(c)
        if d.role in _COORDS:
            if (
                k is None
                or k.codec is not Codec.RAW
                or k.dtype is not DType.FLOAT32
                or (k.shape is not None and k.shape[-1] != _COORDS[d.role])
            ):
                raise ValueError(
                    f"prime: {c!r} ({d.role}) is resized as float32 RAW arrays of "
                    f"{_COORDS[d.role]} values per item (forebay.kinds.set_kinds); its kind is {k}"
                )
        elif d.role not in VALUES:
            raise ValueError(
                f"prime: resizing a {d.role} follower ({c!r}) is not supported; masks, depth "
                "maps, points and boxes are"
            )
        names = _forebay.size_columns(image, list(rows_tbl))
        if names is None:
            raise ValueError(
                f"prime: the manifest records no size of {image!r} to resize its followers by"
            )
        spec = transcode[image]
        assert isinstance(spec, writer.Image)
        w = np.asarray(rows_tbl[names[0]], np.int64)[perm]
        h = np.asarray(rows_tbl[names[1]], np.int64)[perm]
        size = np.asarray(
            [_target_size(max(int(y), 1), max(int(x), 1), spec) for y, x in zip(h, w)], np.int64
        ).reshape(-1, 2)
        packed = pack_follow(w, h, size[:, 1], size[:, 0])
        blobs = np.asarray(refs[c], np.int64)
        order = np.argsort(blobs, kind="stable")
        b, v = blobs[order], packed[order]
        first = np.r_[True, b[1:] != b[:-1]]
        same = v == np.repeat(v[first], np.diff(np.r_[np.flatnonzero(first), len(b)]))
        if not same.all():
            raise ValueError(
                f"prime: a value of {c!r} is shared by rows whose {image!r} resize differently: it "
                "cannot follow both"
            )
        follow[b[first]] = v[first]
        follows[c] = image
    return (follow if follows else None), follows, {c: d.role for c, d in decl.items()}


def _image_job(data: bytes, spec: writer.Image, role: Role) -> tuple[bytes, dict[str, int]]:
    """Transcode one image: decode, resize, encode.

    Runs `forebay_codec::image::transcode` in Rust with the GIL released."""
    from forebay import _forebay

    if data.startswith(CHAT_MAGIC):
        return _forebay.prime_chat_images(data, spec.codec.value, spec.quality), {}
    mask = role in VALUES
    w, h = _forebay.image_size(data)
    nh, nw = _target_size(h, w, spec)
    size = None if (nh, nw) == (h, w) else (nw, nh)
    if spec.codec is Codec.RAW:
        # Checked in Image.__post_init__.
        assert spec.geometry is not None
        oh, ow = spec.geometry.out
        out, _, _ = _forebay.transcode_image(data, mask, size, "raw", out=(oh, ow))
        return out, {"height": oh, "width": ow}
    if spec.codec is Codec.FBZC:
        if mask:
            raise ValueError("fbzc transcode: RGB images only (masks: png)")
        out, tw, th = _forebay.transcode_image(data, False, size, "fbzc", chunk=spec.chunk_kb << 10)
    elif spec.codec is Codec.PNG:
        out, tw, th = _forebay.transcode_image(data, mask, size, "png")
    else:
        if mask:
            raise ValueError("mask transcode: png only (lossless)")
        out, tw, th = _forebay.transcode_image(data, False, size, "jpeg", quality=spec.quality)
    return out, {"height": th, "width": tw}


def prime(
    source: "Dataset | Pack",
    dataset_dir: str | os.PathLike[str],
    *,
    order: "ByColumn | Sequence[int] | NDArray | Pipeline | None" = None,
    columns: Sequence[str] | None = None,
    transcode: "Mapping[str, writer.Image | Video] | None" = None,
    group_rows: int = 64,
    file_mb: int | None = None,
    dry_run: bool = False,
    endpoint: str | None = None,
    rows: Iterable[int] | None = None,
    temp_dir: str | os.PathLike[str] | None = None,
    verify: int = 0,
    workers: int | None = None,
    passes: int | None = None,
    sources: "Sequence[Source]" = (),
    _shard_only: bool = False,
) -> PrimeReport:
    """Write a copy of a dataset in the order that training reads it, optionally re-encoded.

    Reads that were scattered become large and sequential. To let forebay choose the order, sizes
    and formats for a pipeline, use [`prime_for`][forebay.priming.prime_for]. Use `prime` to choose
    them yourself:

    ```python
    fbzc = forebay.writer.Image(forebay.Codec.FBZC)
    report = forebay.prime(
        forebay.Dataset("data/sintel"),
        "data/sintel-primed",
        order=forebay.priming.ByColumn("scene"),
        transcode={"img1": fbzc, "img2": fbzc},
    )
    ```

    The result is an ordinary dataset, which `forebay.Dataset` opens. Its rows have new numbers;
    [`forebay.source_rows`][forebay.source_rows] maps them to the original ones. Values that several
    rows share are stored once. If priming is interrupted, the same call continues where it stopped,
    as long as the source has not changed. See [Priming](../concepts/priming.md).

    Args:
        source: The dataset to copy.
        dataset_dir: The directory, or `s3://` prefix, to write the copy to.
        order: The order of the rows: a pipeline whose first epoch to follow,
            [`ByColumn`][forebay.priming.ByColumn] to group them by a column, or a list of all row
            numbers. `None` keeps the dataset's order.
        columns: The columns of media, tensors and bytes to copy. `None` copies all of them. The
            other columns, whose values are in the manifest, are always copied.
        transcode: How to re-encode columns, as `{column: forebay.writer.Image(...)}` or
            `forebay.writer.Video(...)`. Other columns are copied unchanged.
        group_rows: How many rows to store together. Match it to how the plan reads: the block size
            for `forebay.Blocks`, or 1 if each row is read on its own.
        file_mb: The target size of each file, in MiB. `None` means 1024 on local disk, and 256 in
            an object store, where a file is held in memory until it is uploaded.
        dry_run: Only report what would be written, and estimate its size.
        endpoint: The URL of an S3-compatible service. `None` uses the source's.
        rows: Copy only these rows. `None` copies all of them.
        temp_dir: A directory for temporary files. `None` uses the system's.
        verify: How many rows to decode from both datasets and compare. Copies and lossless
            encodings must match exactly, and lossy ones must reach a PSNR of 30 dB. If they do not,
            the new version is not published. 0 skips this.
        workers: The number of threads that re-encode. `None` uses the video transcode's `workers`,
            or 8.
        passes: 1 reads each value when it is written. 2 first reads the source in its stored order,
            which is faster when the source is slow to respond. `None` chooses by measuring the
            source.

        sources: The pipeline's sources whose geometry a resize changes: `forebay.Image` columns and
            the followers that belong to them (`forebay.Tensor(column, role=, belongs_to=)`, or a
            mask `forebay.Image`). Each follower of a resized image is resized with it, once, in its
            image's frame.

    Returns:
        The report.

    Raises:
        VerifyFailed: The primed data does not match the source. The output keeps its previous
            version.
        RuntimeError: A source file changed during priming.
        TypeError: An option has the wrong type.
        ValueError: The dataset has no column of media, tensors or bytes, `columns` names another
            kind of column, `order` names no column or is not a complete list of rows, a column
            cannot be re-encoded as asked, or `dataset_dir` is not writable storage."""
    dataset_dir = path_str(dataset_dir)
    temp_dir = None if temp_dir is None else path_str(temp_dir)
    from forebay.annotations import check_dataset

    src, out = check_dataset(source, "prime(source=)"), dataset_dir
    # A file is built in memory; on a store it is held until uploaded.
    if file_mb is None:
        file_mb = 256 if "://" in out and not out.startswith("file://") else 1024
    out = location(out)
    from forebay import Pipeline
    from forebay.gop import choose_gop, choose_per_video
    from forebay.writer import Video
    from forebay.kinds import Kind, _kinds_at
    from forebay._manifest import objects_at, read_manifest

    src_uri = src._root
    endpoint = endpoint or getattr(src, "endpoint", None)
    rows_tbl, objs, meta = read_manifest(src_uri, endpoint)
    objs = objects_at(objs, meta["dataset_uri"], src_uri)
    n_src = rows_tbl.num_rows
    cols = list(columns or meta["blob_columns"])
    if not meta["blob_columns"]:
        raise ValueError(
            f"prime(source=): {src_uri} has no column of media, tensors or bytes, only values that "
            "its manifest holds, which are read once at the start: there is nothing to prime"
        )
    if unknown := [c for c in cols if c not in meta["blob_columns"]]:
        raise ValueError(
            f"prime(columns=): {unknown} are not columns of media, tensors or bytes, which are "
            f"{meta['blob_columns']}; the other columns are always copied"
        )
    # A video column's media index goes with it, copied or rebuilt.
    for c in list(cols):
        ic = f"{c}_index"
        if ic in meta["blob_columns"] and ic not in cols:
            cols.insert(cols.index(c) + 1, ic)
    transcode = dict(transcode or {})
    for c, v in transcode.items():
        check_option(v, (writer.Image, Video), f"prime(transcode={{{c!r}: ...}})")
        if isinstance(v, Video) and v.fps is not None:
            raise ValueError(
                f"prime(transcode={{{c!r}: forebay.writer.Video(fps=)}}): fps is the frame rate "
                "of arrays a Writer encodes; a re-encode keeps the video's own"
            )
    ks = _kinds_at(src_uri, endpoint)
    # Unless the declared sources say otherwise (`_follow_plan`).
    role = {c: Role.IMAGE for c in cols}
    for c, v in transcode.items():
        k = ks.get(c)
        if (
            isinstance(v, writer.Image)
            and k is not None
            and k.codec in (Codec.RAW, Codec.NPY, Codec.UTF8, Codec.H264, Codec.HEVC)
        ):
            raise ValueError(
                f"transcode {c}: forebay.writer.Image on a {k.codec} column "
                "(images and masks only; forebay.kinds.set_kinds if the kind is wrong)"
            )
        if (
            isinstance(v, writer.Image)
            and k is not None
            and k.codec is Codec.IMAGES
            and (v.codec not in (Codec.JPEG, Codec.PNG) or _resizes(v))
        ):
            raise ValueError(
                f"transcode {c}: a conversation's images are stored as JPEG or PNG, at the size "
                "their processor gives them: forebay.writer.Image(forebay.Codec.JPEG, quality=)"
            )
    perm = (
        _plan_order(order, n_src) if isinstance(order, Pipeline) else _order(rows_tbl, order, n_src)
    )
    if rows is not None:
        perm = perm[np.isin(perm, np.asarray(rows, np.int64))]
    videos = {c: v for c, v in transcode.items() if isinstance(v, Video)}
    # Index column -> its video column.
    derived: dict[str, str] = {}
    for c in videos:
        ic = f"{c}_index"
        if ic not in meta["blob_columns"]:
            raise ValueError(f"transcode {c}: a video column needs its media index column {ic}")
        derived[ic] = c
        if ic in cols:
            cols.remove(ic)
        cols.insert(cols.index(c) + 1, ic)
    follow_blobs: I64 | None = None
    follows: dict[str, str] = {}
    gop_reports: dict[str, GopReport | PerVideoReport] = {}
    probes: dict[str, dict[tuple[float, int], str]] = {}
    pv_work: list[str] = []
    for c, v in list(videos.items()):
        if v.gop is Gop.PER_VIDEO:
            pipe = v.pipeline or (order if isinstance(order, Pipeline) else None)
            if pipe is None:
                raise ValueError(
                    f"transcode {c}: forebay.writer.Video(gop=forebay.options.Gop.PER_VIDEO) "
                    "needs pipeline= (or order=pipe)"
                )
            pv_work.append(tempfile.mkdtemp(prefix="forebay-pergop-", dir=temp_dir))
            pv_report, probes[c] = choose_per_video(
                pipe, v, src, perm.tolist(), pv_work[-1], endpoint, column=c
            )
            gop_reports[c] = pv_report
            videos[c] = transcode[c] = replace(v, gop=pv_report.gops)
        elif v.gop is Gop.AUTO:
            pipe = v.pipeline or (order if isinstance(order, Pipeline) else None)
            if pipe is None:
                raise ValueError(
                    f"transcode {c}: forebay.writer.Video(gop=forebay.options.Gop.AUTO) "
                    "needs pipeline= (or order=pipe)"
                )
            gop_report = choose_gop(
                pipe,
                spec=v,
                source=src,
                temp_dir=temp_dir,
                endpoint=endpoint,
                rows=perm.tolist() if rows is not None else None,
                column=c,
            )
            gop_reports[c] = gop_report
            if gop_report.chosen is None:
                # Source H.264 beat (or tied) re-encoding: copy video and its index verbatim.
                del videos[c]
                del transcode[c]
                derived.pop(f"{c}_index", None)
            else:
                videos[c] = transcode[c] = replace(v, gop=gop_report.chosen)
    n = len(perm)
    loc = {
        c: (
            np.asarray(rows_tbl[f"{c}_object"]),
            np.asarray(rows_tbl[f"{c}_offset"]),
            np.asarray(rows_tbl[f"{c}_len"]),
        )
        for c in cols
    }
    bt = _blob_table(perm, cols, loc, transcode, derived, set(videos))
    refs, src_bytes = bt.refs, bt.src_bytes
    from forebay import sources as _src

    decl = _src.declared(sources)
    # Each follower is resized with its image, once.
    if decl:
        follow_blobs, follows, declared = _follow_plan(
            decl, transcode, rows_tbl, perm, cols, refs, len(bt.len), ks
        )
        role.update(declared)

    def vlabel(v: Video) -> str:
        g = (
            f"per-video GOP ({len(set(v.gop.values()))} values)"
            if isinstance(v.gop, dict)
            else "encoder GOP"
            if v.gop is None
            else f"gop {v.gop:g} s"
        )
        return f"h264 {g} ({v.encoder.value})" + (
            f" short side {v.short_side}" if v.short_side else ""
        )

    labels = {
        c: (v.label() if isinstance(v, writer.Image) else vlabel(v)) for c, v in transcode.items()
    }
    rep = PrimeReport(
        rows=n,
        columns=cols,
        unique_blobs=len(bt.len),
        blob_refs=n * len(cols),
        source_bytes=src_bytes,
        unique_bytes=int(bt.len.sum()),
        dataset_dir=out,
        gop=gop_reports or None,
        transcoded=labels,
    )
    if dry_run:
        for d in pv_work:
            shutil.rmtree(d, ignore_errors=True)
        _estimate(
            rep,
            bt,
            n,
            cols,
            transcode,
            role,
            [_obj_uri(src_uri, o) for o in objs],
            group_rows,
            file_mb,
            endpoint,
            workers,
        )
        return rep
    remote = out.startswith("s3://")
    if out.startswith(("http://", "https://")):
        raise ValueError("prime: OUT is a local directory or s3:// prefix")
    if not remote:
        os.makedirs(out, exist_ok=True)
    out_uri = out if remote else os.path.abspath(out)

    def i64(xs: Any) -> I64:
        return np.asarray(xs, np.int64)

    b_first, b_len = bt.first, bt.len
    s_first, s_rows, s_u0, s_u1 = _shards.cut_shards(b_first, b_len, n, group_rows, file_mb << 20)
    spec = _shards.Spec(
        src_uri=src_uri,
        endpoint=endpoint,
        out=out_uri,
        cols=cols,
        derived=derived,
        roles=[role.get(c, Role.NONE) for c in cols],
        transcode=transcode,
        group_rows=group_rows,
        perm=perm,
        refs=refs,
        b_follow=follow_blobs,
        follows=follows,
        b_col=bt.col,
        b_obj=bt.obj,
        b_off=bt.off,
        b_len=b_len,
        b_vu=bt.vu,
        b_first=b_first,
        b_srow=bt.srow,
        objects=list(objs),
        s_first=s_first,
        s_rows=s_rows,
        s_u0=s_u0,
        s_u1=s_u1,
        source_version=_source_version(src_uri, endpoint),
        tags=_shards.object_tags([_obj_uri(src_uri, o) for o in objs], endpoint),
    )
    spec.passes = passes or _choose_passes(spec)
    if spec.passes == 2:
        _shards.cut_stages(spec, file_mb << 20)
    elif spec.passes != 1:
        raise ValueError(f"prime(passes={passes}): 1 or 2")
    _shards.save(spec, tasks=_shard_only)
    if _shard_only:
        for d in pv_work:
            shutil.rmtree(d, ignore_errors=True)
        return rep
    done = _shards.done_shards(spec)
    if done:
        rep.notes.append(f"resumed: {len(done)} of {spec.shards} shards were already primed")
    _shards.PROBES[spec.fingerprint] = probes
    try:
        staged = _shards.done_stages(spec)
        for j in range(spec.stages):
            if j not in staged and len(done) < spec.shards:
                _shards.run_stage(spec, j, workers, temp_dir)
        for i in range(spec.shards):
            if i not in done:
                _shards.run_shard(spec, i, workers, temp_dir)
    finally:
        _shards.PROBES.pop(spec.fingerprint, None)
        for d in pv_work:
            shutil.rmtree(d, ignore_errors=True)
    uri_of = [_obj_uri(src_uri, o) for o in objs]

    # Runs on the version before it is published.
    def check(staged: M.Staged) -> None:
        if verify:
            # (resized followers are not checked: their image's check covers the resize)
            rep.verify = _verify(
                rows_tbl,
                uri_of,
                perm,
                out_uri,
                [c for c in cols if c not in follows],
                transcode,
                derived,
                role,
                verify,
                endpoint,
            )
            failed = [c for c, v in rep.verify.items() if not v["ok"]]
            if failed:
                raise errors.VerifyFailed(rep, failed, staged.dir)

    committed = _shards.commit_spec(spec, src, check=check)
    rep.notes.extend(committed.notes)
    rep.out_bytes = committed.out_bytes
    rep.stored_bytes = committed.stored_bytes
    return rep


@dataclass(frozen=True)
class _Frame:
    """The frame a resized image's followers map back to: the image's size in the first source.

    The size is per row. A follower's coordinates in the primed dataset scale back to that source
    by `width / <image width>` and `height / <image height>` (the primed sizes the manifest
    records).

    Attributes:
        followers: The columns resized with the image.
        width: Each row's image width in the first source.
        height: Each row's image height in the first source."""

    followers: tuple[str, ...]
    width: I64
    height: I64


def _provenance(ds: "str | Dataset", endpoint: str | None = None) -> dict[str, _Frame]:
    """Return what priming recorded about each image it resized with its followers.

    Priming a primed dataset again keeps the first source's frame, so coordinates are never scaled
    twice.

    Args:
        ds: The primed dataset, or its location.
        endpoint: The URL of an S3-compatible service, if `ds` is a location on one.

    Returns:
        `{image column: _Frame}`; empty for a dataset no prime resized followers of."""
    import json

    from forebay import _forebay

    uri = ds if isinstance(ds, str) else ds._root
    endpoint = endpoint if isinstance(ds, str) else getattr(ds, "endpoint", None)
    try:
        path = M.manifest_path(uri.rstrip("/") + "/_forebay", endpoint)
    except FileNotFoundError:
        return {}
    if M.PROVENANCE_FILE not in {n for n, _, _, _ in _forebay.penstock_index(path, endpoint)}:
        return {}
    t, meta = _table.decode(_table.get(f"{path}/{M.PROVENANCE_FILE}", endpoint))
    return {
        image: _Frame(
            tuple(cols),
            np.asarray(t[f"{image}_width"], np.int64),
            np.asarray(t[f"{image}_height"], np.int64),
        )
        for image, cols in json.loads(meta["followers"]).items()
    }


def _provenance_table(frames: Mapping[str, _Frame]) -> bytes:
    """The provenance table of a version (`M.PROVENANCE_FILE`).

    It has two columns per image, and the image's followers in its metadata."""
    import json

    cols: dict[str, I64] = {}
    for image, f in frames.items():
        cols[f"{image}_width"] = f.width
        cols[f"{image}_height"] = f.height
    return _table.encode(
        cols, metadata={"followers": json.dumps({k: list(f.followers) for k, f in frames.items()})}
    )


#: Unique blobs per transcoded image column a dry run transcodes to estimate the output size.
ESTIMATE_SAMPLE = 32


@dataclass
class _Blobs:
    """A prime's unique blobs, in write order (`_blob_table`)."""

    #: The column index of each blob's first use.
    col: I64
    obj: I64
    off: I64
    len: I64
    #: A derived index blob's video blob (-1 otherwise).
    vu: I64
    #: Each blob's first primed row.
    first: I64
    #: A video blob's first source row (-1 otherwise).
    srow: I64
    #: Per column, each primed row's blob.
    refs: dict[str, I64]
    src_bytes: int


def _blob_table(
    perm: I64,
    cols: Sequence[str],
    loc: Mapping[str, tuple[NDArray, NDArray, NDArray]],
    transcode: "Mapping[str, writer.Image | Video]",
    derived: Mapping[str, str],
    videos: set[str],
) -> _Blobs:
    """The unique blobs of the primed rows `perm`, and each row's blob per column.

    Blobs are numbered in first-use order: rows in the new order, a row's columns together. A blob
    is its bytes' range and its transcode (not its column: a frame used as img2 and as the next
    pair's img1 is one blob; a raw and a transcoded copy of the same bytes are two). A video's index
    column is rebuilt from its video's new encode, so it is keyed by that video's blob. Computed in
    Rust (`forebay_plan::prime::blob_table`) on the arrays in place."""
    from forebay import _forebay

    groups: dict[str, int] = {}
    spec: list[tuple[NDArray, NDArray, NDArray, int, int, bool]] = []
    for c in cols:
        o, off, ln = (np.ascontiguousarray(a, np.int64) for a in loc[c])
        spec.append(
            (
                o,
                off,
                ln,
                groups.setdefault(repr(transcode.get(c)), len(groups)),
                cols.index(derived[c]) if c in derived else -1,
                c in videos,
            )
        )
    t = _forebay.prime_blob_table(np.ascontiguousarray(perm, np.int64), spec)

    def a(b: bytearray) -> I64:
        return np.frombuffer(b, np.int64)

    return _Blobs(
        col=a(t["col"]),
        obj=a(t["obj"]),
        off=a(t["off"]),
        len=a(t["len"]),
        vu=a(t["vu"]),
        first=a(t["first"]),
        srow=a(t["srow"]),
        refs={c: a(r) for c, r in zip(cols, t["refs"])},
        src_bytes=int(t["src_bytes"]),
    )


def _estimate(
    rep: PrimeReport,
    bt: "_Blobs",
    n: int,
    cols: Sequence[str],
    transcode: "Mapping[str, writer.Image | Video]",
    role: Mapping[str, Role],
    uri_of: Sequence[str],
    group_rows: int,
    file_mb: int,
    endpoint: str | None,
    workers: int | None,
) -> None:
    """Fill a dry run's `estimated_out_bytes` and `estimated_stored_bytes`.

    Copied columns are exact. A transcoded image column is scaled by the size ratio of up to
    `ESTIMATE_SAMPLE` of its blobs, transcoded here. Video columns count at their source size (an
    encode per sample would take too long). The framing is `_shards.framing_bytes` over the shards
    `prime` would cut."""
    from forebay.writer import Video

    out = 0.0
    for ci, c in enumerate(cols):
        us = np.flatnonzero(bt.col == ci)
        src = int(bt.len[us].sum())
        if not len(us):
            continue
        t = transcode.get(c)
        if isinstance(t, writer.Image) and src:
            pick = [
                int(us[int(i)])
                for i in np.linspace(0, len(us) - 1, min(ESTIMATE_SAMPLE, len(us))).round()
            ]
            pick = [u for u in dict.fromkeys(pick) if bt.len[u]]
            raw = [
                _read(uri_of[int(bt.obj[u])], int(bt.off[u]), int(bt.len[u]), endpoint)
                for u in pick
            ]
            with cf.ThreadPoolExecutor(workers or _shards.default_workers(transcode)) as pool:
                got = list(
                    pool.map(lambda b: len(_image_job(b, t, role.get(c, Role.IMAGE))[0]), raw)
                )
            out += src * sum(got) / max(sum(len(b) for b in raw), 1)
        else:
            if isinstance(t, Video):
                rep.notes.append(
                    f"estimate: {c} counted at its source size (video encodes are not sampled)"
                )
            out += src
    s_first, s_rows, _, _ = _shards.cut_shards(bt.first, bt.len, n, group_rows, file_mb << 20)
    groups = [
        min(group_rows, int(r) - g0) for r in s_rows.tolist() for g0 in range(0, int(r), group_rows)
    ]
    rep.estimated_out_bytes = int(out)
    rep.estimated_stored_bytes = int(out) + _shards.framing_bytes(len(cols), groups, len(s_first))


def _source_version(src_uri: str, endpoint: str | None) -> str:
    """The source manifest's current version: its penstock's name.

    A re-index is a new one; numbers are not reused."""
    d = M.manifest_path(src_uri.rstrip("/") + "/_forebay", endpoint)
    return d.rstrip("/").rsplit("/", 1)[-1]


def _read(uri: str, off: int, ln: int, endpoint: str | None) -> bytes:
    with M.open_ranged(uri, endpoint) as f:
        f.seek(off)
        data: bytes = f.read(ln)
        return data


def _psnr(a: NDArray, b: NDArray) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(10 * np.log10(255.0**2 / max(np.mean((a - b) ** 2), 1e-12)))


def _video_frames(data: bytes, k: int, size: tuple[int, int] | None = None) -> list[NDArray]:
    """The first `k` frames of the video in `data` as RGB `[H, W, 3]`.

    They are area-resized to `size` `(width, height)`."""
    from forebay import _forebay

    return [
        np.frombuffer(b, np.uint8).reshape(h, w, 3)
        for b, w, h in _forebay.decode_video_frames(data, k, size)
    ]


def _pixels(data: bytes, mask: bool) -> NDArray:
    """Decoded samples (forebay_codec::image::transcode::decode) as an array [H, W, C]."""
    from forebay import _forebay

    b, w, h, c, size = _forebay.decode_image(data, mask)
    return np.frombuffer(b, ">u2" if size == 2 else np.uint8).reshape(h, w, c)


def _verify_image(
    src: bytes, primed: bytes, t: "writer.Image", role: Role
) -> tuple[bool, list[float]]:
    """(the primed image matches the source transcoded again, PSNRs of a lossy codec)."""
    from forebay import _forebay

    if src.startswith(CHAT_MAGIC):
        off = _forebay.chat_image_differences(src, primed)
        if t.lossless:
            return not any(off), []
        return True, [float(10 * np.log10(255.0**2 / max(d, 1e-12))) for d in off]
    mask = role in VALUES
    w, h = _forebay.image_size(src)
    nh, nw = _target_size(h, w, t)
    size = None if (nh, nw) == (h, w) else (nw, nh)
    if t.codec is Codec.RAW:
        # Checked in Image.__post_init__.
        assert t.geometry is not None
        raw, _, _ = _forebay.transcode_image(src, mask, size, "raw", out=t.geometry.out)
        return primed == raw, []
    # Lossless: the resized source pixels.
    ref, _, _ = _forebay.transcode_image(src, mask, size, "png")
    want, got = _pixels(ref, mask), _pixels(primed, mask)
    if got.shape != want.shape:
        return False, []
    if t.lossless:
        return bool(np.array_equal(got, want)), []
    return True, [_psnr(got, want)]


def _verify(
    rows_tbl: "_table.Table",
    uri_of: Sequence[str],
    perm: I64,
    out_uri: str,
    cols: Sequence[str],
    transcode: "Mapping[str, writer.Image | Video]",
    derived: Mapping[str, str],
    role: Mapping[str, Role],
    k: int,
    endpoint: str | None,
) -> dict[str, dict[str, int | str | bool | float]]:
    """Compare k sampled rows of the primed dataset with the source, per column.

    See the module doc."""
    from forebay.writer import Video
    from forebay._manifest import objects_at, read_manifest

    brows, bobjs, bmeta = read_manifest(out_uri, endpoint)
    bobjs = objects_at(bobjs, bmeta["dataset_uri"], out_uri)
    b_uri = [_obj_uri(out_uri, o) for o in bobjs]
    pick = sorted(
        set(np.linspace(0, len(perm) - 1, min(k, len(perm))).round().astype(int).tolist())
    )
    res: dict[str, dict[str, int | str | bool | float]] = {}
    for c in cols:
        if c in derived:
            continue
        t = transcode.get(c)
        mode = (
            "bytes" if t is None else "psnr" if isinstance(t, Video) or not t.lossless else "pixels"
        )
        ps: list[float] = []
        ok = True
        for new in pick:
            r = int(perm[new])
            sb = _read(
                uri_of[int(rows_tbl[f"{c}_object"][r])],
                int(rows_tbl[f"{c}_offset"][r]),
                int(rows_tbl[f"{c}_len"][r]),
                endpoint,
            )
            bb = _read(
                b_uri[int(brows[f"{c}_object"][new])],
                int(brows[f"{c}_offset"][new]),
                int(brows[f"{c}_len"][new]),
                endpoint,
            )
            if t is None:
                ok &= sb == bb
            elif isinstance(t, Video):
                got_frames = _video_frames(bb, 8)
                if not got_frames:
                    ok = False
                    continue
                h, w = got_frames[0].shape[:2]
                want_frames = _video_frames(sb, len(got_frames), (w, h))
                ok &= len(want_frames) == len(got_frames)
                ps += [_psnr(x, y) for x, y in zip(want_frames, got_frames)]
            else:
                same, p = _verify_image(sb, bb, t, role[c])
                ok &= same
                ps += p
        v: dict[str, int | str | bool | float] = {"rows": len(pick), "mode": mode, "ok": bool(ok)}
        if ps:
            psnr_min = float(np.min(ps))
            v.update(psnr_mean=float(np.mean(ps)), psnr_min=psnr_min)
            v["ok"] = bool(ok and psnr_min > 30.0)
        res[c] = v
    return res


def _obj_uri(src_uri: str, obj: str) -> str:
    """A store-relative object name as a URI in the dataset's store."""
    scheme, store, _ = M.split(src_uri)
    if scheme == "file":
        # Windows: the object's own drive, C:/...
        return os.path.join(os.sep, obj)
    return f"{scheme}://{store}/{obj}"


def on_rows_of(pipe: "Pipeline", src: "Dataset") -> "Pipeline":
    """Return `pipe` reading dataset `src`, a primed dataset of its source or a sample of one.

    The per-row inputs keyed by the source's rows (the plan's weights tuple, an image engine's
    `bucket_of` list, a video engine's per-video buckets and crop boxes, a `UnitTable`'s videos)
    follow their rows (`forebay.source_rows`), so they stay attached to the same samples. Boxes in
    source pixels (video crop boxes, unit boxes) are scaled to each primed video's size.

    Args:
        pipe: The pipeline over the original dataset.
        src: The primed dataset (or sample) to read instead.
    """
    import forebay

    p2 = replace(pipe, plan=replace(pipe.plan, dataset=src))
    rows = forebay.source_rows(p2)
    n_src = len(forebay.source_rows(pipe))

    def remap(v: Sequence[Any]) -> tuple[Any, ...]:
        return tuple(np.asarray(v)[rows].tolist()) if len(v) == n_src else tuple(v)

    w = pipe.plan.weights
    if (
        isinstance(w, (tuple, list))
        and len(w)
        and all(isinstance(x, (int, float, np.integer, np.floating)) for x in w[:8])
    ):
        p2 = replace(p2, plan=replace(p2.plan, weights=remap(w)))
    ims: dict[str, Any] = {}
    for name in ("_image",):
        im = getattr(p2, name)
        if im is not None and isinstance(im.bucket_of, (list, tuple)):
            ims[name] = replace(im, bucket_of=list(remap(im.bucket_of)))
    more = tuple(
        replace(m, bucket_of=list(remap(m.bucket_of)))
        if isinstance(m.bucket_of, (list, tuple))
        else m
        for m in p2._more_images
    )
    # `Fields(rows=)` stages hold the source's rows: each primed row's anchor is its source row.
    maps = tuple(
        m.on_rows(rows) if isinstance(m, Offsets) and m.key == Meta.ROW.value else m
        for m in p2._maps
    )
    p2 = replace(p2, **ims, _more_images=more, _maps=maps)
    if p2._video is None and not p2._more_videos and not isinstance(p2._units, forebay._UnitTable):
        return p2
    vcol = (p2._video or next(iter(p2._more_videos), None) or forebay._Video()).column
    # Per primed row: primed / source size, x and y.
    scale = _video_scales(pipe.plan.dataset, src, rows, vcol)

    def boxes(
        bx: Sequence[Sequence[float]], at: Sequence[int]
    ) -> tuple[tuple[float, float, float, float], ...]:
        return tuple(
            (b[0] * scale[i][0], b[1] * scale[i][1], b[2] * scale[i][0], b[3] * scale[i][1])
            for b, i in zip(bx, at)
        )

    def video_lane(vd: "_Video") -> "_Video":
        if vd.sample_buckets is not None and len(vd.sample_buckets) == n_src:
            vd = replace(vd, sample_buckets=remap(vd.sample_buckets))
        if vd.crop is not None and not isinstance(vd.crop, VideoCrop) and len(vd.crop) == n_src:
            vd = replace(vd, crop=boxes(remap(vd.crop), range(len(rows))))
        return vd

    if p2._video is not None:
        p2 = replace(p2, _video=video_lane(p2._video))
    p2 = replace(p2, _more_videos=tuple(video_lane(v) for v in p2._more_videos))
    ut = p2._units
    if isinstance(ut, forebay._UnitTable):
        new = {int(r): i for i, r in enumerate(rows)}
        # Units of videos not primed are dropped.
        keep = [k for k, v in enumerate(ut.video) if int(v) in new]
        at = [new[int(ut.video[k])] for k in keep]
        ut = forebay._UnitTable(
            video=tuple(at),
            start=tuple(ut.start[k] for k in keep),
            end=tuple(ut.end[k] for k in keep),
            box=None if ut.box is None else boxes([ut.box[k] for k in keep], at),
            clamp=None if ut.clamp is None else tuple(ut.clamp[k] for k in keep),
        )
        p2 = replace(p2, _units=ut)
    return p2


def _video_scales(
    source: "Dataset | Pack", primed: "Dataset", rows: I64, column: str
) -> list[tuple[float, float]]:
    """Per primed row: (primed width / source width, primed height / source height).

    Of video column `column`; 1 where unknown."""
    from forebay import _forebay
    from forebay.annotations import attributes

    a, b = attributes(source), attributes(primed)
    an, bn = (
        _forebay.size_columns(column, list(a.keys())),
        _forebay.size_columns(column, list(b.keys())),
    )
    if an is None or bn is None:
        return [(1.0, 1.0)] * len(rows)
    sw, sh = np.asarray(a[an[0]], np.float64)[rows], np.asarray(a[an[1]], np.float64)[rows]
    pw, ph = np.asarray(b[bn[0]], np.float64), np.asarray(b[bn[1]], np.float64)
    return [
        (
            pw[i] / sw[i] if sw[i] > 0 and pw[i] > 0 else 1.0,
            ph[i] / sh[i] if sh[i] > 0 and ph[i] > 0 else 1.0,
        )
        for i in range(len(rows))
    ]


def _lane_geometry(im: "_Image") -> Geometry | None:
    """Return the deterministic resize of image engine spec `im`, or None (random crops).

    The result is a Letterbox / ShortSide / Squash / Whole."""
    # A built pipeline's spec (Pipeline._finalized).
    assert im.size is not None
    oh, ow = im.size
    # An int crop_resize is stored as a 1-tuple (the short side).
    cr = im.crop_resize
    if im.crop is Crop.NONE:
        return Letterbox((oh, ow), (oh, ow)) if im.letterbox else Whole((oh, ow))
    if im.crop is Crop.CENTER and cr is not None:
        if len(cr) == 1:
            return ShortSide(cr[0], (oh, ow))
        # (h, w): the resize before the centre crop.
        rh, rw = cr
        return Letterbox((rh, rw), (oh, ow)) if im.letterbox else Squash((rh, rw), (oh, ow))
    return None


def plan_prime(
    pipe: "Pipeline", codec: Codec | None = None, store: PrimeStore = PrimeStore.COMPACT
) -> "tuple[dict[str, writer.Image | Video], dict[str, EngineChange], list[str]]":
    """Return what [`prime_for`][forebay.priming.prime_for] would choose, without writing anything.

    [What prime_for chooses](../concepts/priming.md#what-prime_for-chooses) explains the choices.

    Args:
        pipe: The pipeline.
        codec: The image format. `None` uses FBZC if nvCOMP is installed. Without it, JPEG for a
            lossy source and PNG for a lossless one.
        store: Whether to store encoded images (`PrimeStore.COMPACT`) or decoded and resized ones
            (`OUTPUT`).

    Returns:
        `(specs, engine, notes)`: how each column would be re-encoded, the settings of the image
        engine that would change, and the reasons.

    Raises:
        ValueError: `store` is `OUTPUT`, and the pipeline has random crops or a resize other than
            `Interpolation.AREA`.
        TypeError: `codec` or `store` is a string."""
    from forebay import _nvcomp_path
    from forebay.writer import Video

    store = PrimeStore.of(store, "plan_prime(store=)")
    if codec is not None:
        codec = Codec.of_any(codec, "plan_prime(codec=)", (Codec.JPEG, Codec.FBZC, Codec.PNG))
    nvcomp = _nvcomp_path() is not None
    specs: dict[str, writer.Image | Video] = {}
    lane: dict[str, EngineChange] = {}
    notes: list[str] = []
    lossy = _lossy_columns(pipe)
    built = pipe._finalized()
    # (masks and depth maps follow their image: copied, or resized with it)
    images = _pictures(built)
    for column in dict.fromkeys(x.column for x in images):
        readers = [x for x in images if x.column == column]
        im, *more = readers
        if any(not _is_rgb8(m) for m in readers):
            non_rgb = next(m for m in readers if not _is_rgb8(m))
            if store is PrimeStore.OUTPUT:
                raise ValueError(
                    f"store=forebay.options.PrimeStore.OUTPUT: {column} reads {non_rgb.pixels} "
                    "(stored tensors are 8-bit RGB); use store=forebay.options.PrimeStore.COMPACT"
                )
            notes.append(
                f"{column}: kept as stored ({non_rgb.pixels}; image transcoding only supports "
                "8-bit RGB)"
            )
            continue
        assert im.size is not None
        oh, ow = im.size
        g = _lane_geometry(im)
        if store is PrimeStore.OUTPUT and any(
            d.belongs_to == column for d in _declared_sources(pipe)
        ):
            raise ValueError(
                f"store=forebay.options.PrimeStore.OUTPUT: other sources belong to {column}, and "
                "stored tensors have no crop for them to follow; use "
                "store=forebay.options.PrimeStore.COMPACT"
            )
        fixed = _unresizable(pipe, column)
        if more:
            if store is PrimeStore.OUTPUT:
                raise ValueError(
                    f"store=forebay.options.PrimeStore.OUTPUT: several images read {column}, and "
                    "the stored tensors would be one image's; use "
                    "store=forebay.options.PrimeStore.COMPACT"
                )
            # (what every image of the column can be cut from)
            g = g if all(_lane_geometry(m) == g for m in more) else None
            sizes = [m.size for m in (im, *more) if m.size is not None]
            oh, ow = max(sizes, key=min)
        # Keep lossless sources lossless (FBZC with nvCOMP, else PNG); JPEG only if lossy or asked.
        col_codec = codec or (
            Codec.FBZC if nvcomp else Codec.JPEG if im.column in lossy else Codec.PNG
        )
        side = max(256, 32 * round(1.43 * min(oh, ow) / 32))
        short_edge = None
        if im.crop is Crop.SHORT_EDGE and im.crop_resize is not None:
            # (detectron2 / YOLO short-side choices, long side capped: store the largest it can ask)
            short_edge = (int(max(im.crop_resize[:-2])), int(im.crop_resize[-2]))
        if store is PrimeStore.OUTPUT:
            if g is None:
                raise ValueError(
                    f"store=forebay.options.PrimeStore.OUTPUT: {im.column} has random crops "
                    "(only deterministic engines)"
                )
            if im.interpolation is not Interpolation.AREA:
                raise ValueError(
                    f"store=forebay.options.PrimeStore.OUTPUT: {im.column} resizes with "
                    f"{im.interpolation}, and priming "
                    "resizes by area averaging, so the stored tensors would not be the engine's. "
                    "Use "
                    "interpolation=forebay.Interpolation.AREA on the sizing transform, or "
                    "store=forebay.options.PrimeStore.COMPACT"
                )
            specs[im.column] = writer.Image(Codec.RAW, geometry=g)
            lane[im.column] = {"tensor": (3, oh, ow)}
            notes.append(
                f"{im.column}: the engine's output, raw uint8 [3, {oh}, {ow}] (tensor engine)"
            )
            continue
        spec: writer.Image
        if fixed is not None:
            spec, why = writer.Image(col_codec, quality=95), f" (the images' own size: {fixed})"
        elif short_edge is not None:
            spec = writer.Image(
                col_codec, short_side=short_edge[0], max_side=short_edge[1], quality=95
            )
            why = " (short-edge resize: the largest short side and the long-side cap)"
        elif g:
            spec, why = writer.Image(col_codec, geometry=g, quality=95), ""
            if im.interpolation is not Interpolation.AREA:
                why = (
                    " (area resize: pixels differ slightly from the engine's "
                    f"{im.interpolation.value}; "
                    "interpolation=forebay.Interpolation.AREA matches)"
                )
        elif im.crop in (Crop.PATCH, Crop.GRID) or im.at is not None:
            # (a point's columns are in the pixels of the stored image)
            what = "patches" if im.at is None else "crops at a point"
            spec, why = writer.Image(col_codec, quality=95), f" ({what}: the images' own size)"
        else:
            spec = writer.Image(col_codec, short_side=side, quality=95)
            why = f" (random crops: short side {side})"
        if codec is None and not nvcomp and col_codec is Codec.PNG:
            why += (
                " (lossless source, no nvCOMP: PNG; codec=forebay.Codec.JPEG accepts lossy pixels)"
            )
        specs[im.column] = spec
        lane[im.column] = {"format": ImageFormat.FBZC} if col_codec is Codec.FBZC else {}
        notes.append(f"{im.column}: {spec.label()}{why}")
    chats = [d.decoder.column for d in built._decoders if d.decoder.name == CHAT_IMAGES]
    for column in dict.fromkeys(chats):
        if store is PrimeStore.OUTPUT:
            raise ValueError(
                f"store=forebay.options.PrimeStore.OUTPUT: {column} holds each conversation's own "
                "number of images; use store=forebay.options.PrimeStore.COMPACT"
            )
        # They are decoded on the CPU, so a lossless copy is a PNG.
        jpeg = codec is Codec.JPEG or (codec is None and _lossy_chat(pipe.plan.dataset, column))
        spec = writer.Image(Codec.JPEG if jpeg else Codec.PNG, quality=95)
        specs[column] = spec
        notes.append(
            f"{column}: {spec.label()} at the processor's size"
            + (
                ""
                if jpeg or codec is not None
                else " (lossless source; codec=forebay.Codec.JPEG accepts lossy pixels)"
            )
        )
    for vd in ((built._video,) if built._video is not None else ()) + built._more_videos:
        vside = _video_short_side(pipe, vd)
        whole = vd.whole
        specs[vd.column] = Video(gop=None if whole else Gop.AUTO, short_side=vside, pipeline=pipe)
        notes.append(
            f"{vd.column}: H.264, "
            + (f"short side at most {vside}" if vside else "source size")
            + (", encoder GOP (whole videos)" if whole else ", GOP measured")
        )
    return specs, lane, notes


def _pictures(pipe: "Pipeline") -> "list[_Image]":
    """`pipe`'s images, without its masks and depth maps (which have no `pixels`)."""
    images = (pipe._image, *pipe._more_images)
    return [x for x in images if x is not None and x.pixels is not None]


def _is_rgb8(im: "_Image") -> bool:
    """Whether `im` reads 8-bit 3-channel RGB (the only layout image transcoding writes)."""
    return im.pixels is not None and im.pixels.channels == 3 and im.pixels.dtype is DType.UINT8


def _declared_sources(pipe: "Pipeline") -> "list[_declare.Source]":
    """`pipe`'s images and followers, by dataset column."""
    from forebay import sources

    return sources.declared(pipe._sources)


def _unresizable(pipe: "Pipeline", image: str) -> str | None:
    """Why priming cannot resize the followers of `image` with it, or None if it can."""
    from forebay import _forebay
    from forebay._manifest import read_manifest
    from forebay.kinds import _kinds_of

    following = [
        d for d in _declared_sources(pipe) if d.belongs_to == image and d.role is not Role.NONE
    ]
    if not following:
        return None
    ds = pipe.plan.dataset
    rows, _, meta = read_manifest(ds._root, getattr(ds, "endpoint", None))
    if _forebay.size_columns(image, list(rows)) is None:
        return "the dataset does not record the images' sizes"
    ks = _kinds_of(ds)
    for d in following:
        k = ks.get(d.column)
        if d.column not in meta["blob_columns"]:
            return f"{d.column} is a column of the table"
        if d.role in _COORDS:
            sound = (
                k is not None
                and k.codec is Codec.RAW
                and k.dtype is DType.FLOAT32
                and (k.shape is None or k.shape[-1] == _COORDS[d.role])
            )
        else:
            arrays = (Codec.RAW, Codec.NPY, Codec.FBZC)
            sound = d.role in VALUES and (k is None or k.codec not in arrays)
        if not sound:
            return f"{d.column} ({d.role}) cannot be resized"
    return None


def _lossy_columns(pipe: "Pipeline") -> set[str]:
    """The image engines' columns whose source codec is lossy (JPEG, AVIF, WebP).

    Priming those as JPEG makes no lossless source lossy."""
    from forebay.kinds import _kinds_of

    cols = [x.column for x in _pictures(pipe)]
    if not cols:
        return set()
    ks = _kinds_of(pipe.plan.dataset)
    known = {c for c in cols if c in ks and ks[c].codec not in (Codec.OPAQUE, Codec.AUTO)}
    out = {c for c in known if ks[c].codec in _LOSSY}
    unknown = [c for c in cols if c not in known]
    # Packed sources often record no codec: sniff the bytes.
    if unknown:
        sniffed = _sniff_codecs(pipe.plan.dataset, unknown)
        out |= {c for c in unknown if sniffed.get(c) in _LOSSY}
    return out


def _codec_of(head: bytes) -> Codec | None:
    """The codec of the image that starts with `head` (16 bytes), or None."""
    if head[:3] == b"\xff\xd8\xff":
        return Codec.JPEG
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return Codec.PNG
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return Codec.WEBP
    if head[4:8] == b"ftyp" and head[8:12] in (b"avif", b"avis"):
        return Codec.AVIF
    if head[:4] in (b"II*\0", b"MM\0*", b"II+\0", b"MM\0+"):
        return Codec.TIFF
    if head[:12] == b"\0\0\0\x0cjP  \r\n\x87\n" or head[:4] == b"\xff\x4f\xff\x51":
        return Codec.JPEG2000
    return None


def _lossy_chat(src: "Dataset | Pack", column: str, samples: int = 32) -> bool:
    """Whether the images of a sample of `column`'s conversations are all lossy (or there are none).

    A row of `Codec.IMAGES` names its images' lengths before their bytes."""
    from forebay._manifest import objects_at, read_manifest
    from forebay.ingest._vision import image_heads

    uri, endpoint = src._root, getattr(src, "endpoint", None)
    rows_tbl, objs, meta = read_manifest(uri, endpoint)
    objs = objects_at(objs, meta["dataset_uri"], uri)
    o, off, ln = (np.asarray(rows_tbl[f"{column}_{k}"]) for k in ("object", "offset", "len"))
    # The largest rows of evenly spaced runs: a row without images is only a header.
    runs = np.array_split(np.arange(len(ln)), min(samples, len(ln))) if len(ln) else []
    for run in runs:
        r = int(run[np.argmax(ln[run])])
        row = _read(_obj_uri(uri, objs[int(o[r])]), int(off[r]), int(ln[r]), endpoint)
        if any(_codec_of(h) not in _LOSSY for h in image_heads(row)):
            return False
    return True


def _sniff_codecs(src: "Dataset | Pack", cols: Sequence[str], samples: int = 8) -> dict[str, Codec]:
    """Each column's image codec, from the first bytes of `samples` evenly spaced blobs.

    JPEG, PNG, WebP, AVIF, TIFF or JPEG 2000 when every sample agrees; absent otherwise (mixed,
    unknown, or unreadable)."""
    from forebay._manifest import objects_at, read_manifest

    uri, endpoint = src._root, getattr(src, "endpoint", None)
    try:
        rows_tbl, objs, meta = read_manifest(uri, endpoint)
    except Exception:  # noqa: BLE001
        # No manifest to read: nothing is known.
        return {}
    objs = objects_at(objs, meta["dataset_uri"], uri)
    n = rows_tbl.num_rows
    picks = (
        sorted(set(np.linspace(0, n - 1, min(samples, n)).round().astype(int).tolist()))
        if n
        else []
    )
    out: dict[str, Codec] = {}
    for c in cols:
        if f"{c}_object" not in rows_tbl:
            continue
        o, off = np.asarray(rows_tbl[f"{c}_object"]), np.asarray(rows_tbl[f"{c}_offset"])
        try:
            found = {
                _codec_of(_read(_obj_uri(uri, objs[int(o[r])]), int(off[r]), 16, endpoint))
                for r in picks
            }
        except Exception:  # noqa: BLE001
            # Unreadable: leave the column unknown.
            continue
        if len(found) == 1 and (k := found.pop()) is not None:
            out[c] = k
    return out


def _video_short_side(pipe: "Pipeline", vd: "_Video") -> int | None:
    """The short side a primed video needs for engine `vd`, or None (the source size).

    None when nothing would shrink. Per video: the source resolution at which its region (its crop
    box, else the whole frame) maps to its output size (its bucket's, else `size`) one to one, with
    1.43x headroom for random crop jitter or unit boxes; the largest over the videos (the encode
    never scales a smaller video up). Without the videos' sizes in the manifest: the largest output
    side, with the headroom when cropping."""
    from forebay import _forebay
    from forebay.annotations import attributes
    from forebay.options import VideoCrop

    # A built pipeline's spec (Pipeline._finalized).
    assert vd.size is not None
    shapes = [tuple(b[1:]) for b in vd.buckets] if vd.buckets else [tuple(vd.size)]
    jitter = any(vd.crop_jitter) or vd.crop is VideoCrop.UNITS
    head = 1.43 if jitter else 1.0
    a = attributes(pipe.plan.dataset)
    names = _forebay.size_columns(vd.column, list(a.keys()))
    boxes = vd.crop if vd.crop is not None and not isinstance(vd.crop, VideoCrop) else None
    if names is None or vd.crop is VideoCrop.UNITS:
        oh, ow = max(shapes, key=lambda s: max(s))
        side = int(max(oh, ow) * (1.43 if vd.crop is not None or jitter else 1.0))
        return side + side % 2
    ws, hs = np.asarray(a[names[0]], np.float64), np.asarray(a[names[1]], np.float64)
    need, src_short = 0.0, 0.0
    for v in range(len(ws)):
        w, h = ws[v], hs[v]
        if not (w > 0 and h > 0):
            continue
        if vd.sample_buckets is not None:
            oh, ow = shapes[vd.sample_buckets[v]]
        else:
            # The bucket nearest the video's aspect, as the lane picks it.
            oh, ow = min(shapes, key=lambda s: abs(np.log((s[0] / s[1]) / (h / w))))
        bw, bh = (
            (boxes[v][2] - boxes[v][0], boxes[v][3] - boxes[v][1]) if boxes is not None else (w, h)
        )
        # Output pixels per source pixel.
        scale = max(ow / bw, oh / bh) * head
        need = max(need, min(w, h) * scale)
        src_short = max(src_short, min(w, h))
    if need == 0 or need >= src_short:
        return None
    side = int(np.ceil(need))
    return side + side % 2


def _group_rows_for(pipe: "Pipeline") -> int:
    """Rows per row group for `pipe`'s read unit.

    A block's rows (`Blocks`, `Runs`), 1 for item reads (a global shuffle), 1024 for sequential
    reads, and 64 for window plans (they read blocks of `block_mb`)."""
    from forebay.options import Blocks, Runs, Shuffle

    sh = pipe.plan.shuffle
    if pipe.plan._window is not None:
        return 64
    if isinstance(sh, Blocks):
        return max(1, sh.block)
    if isinstance(sh, Runs):
        return max(1, sh.k)
    return 1024 if sh is Shuffle.NONE else 1


def _read_columns(pipe: "Pipeline") -> list[str] | None:
    """The blob columns `pipe`'s engines read.

    `None` (prime every column) for a patches engine or an unscoped `.python`."""
    if pipe._patches is not None or (pipe._python is not None and pipe._python.columns is None):
        return None
    cols: list[str] = []

    def add(c: str) -> None:
        if c not in cols:
            cols.append(c)

    for im in (x for x in (pipe._image, *pipe._more_images) if x is not None):
        add(im.column)
        if im.clips is not None and im.clips.extra is not None:
            add(im.clips.extra.blob)
    for vd in ((pipe._video,) if pipe._video is not None else ()) + pipe._more_videos:
        # Its index column follows it into the primed dataset.
        add(vd.column)
        for f in vd.feats:
            # The tensor columns read with each clip.
            add(f[0])
    if pipe._audio is not None:
        add(pipe._audio.blob)
    for name, *_ in pipe._tensors:
        add(name)
    if pipe._python is not None and pipe._python.columns is not None:
        for c in pipe._python.columns:
            add(c)
    for d in pipe._decoders:
        add(d.decoder.column)
    for c in pipe._bytes:
        add(c)
    return cols or None


def choose_frames(
    pipe: "Pipeline",
    specs: "Mapping[str, writer.Image | Video]",
    *,
    candidates: Sequence[int] = (2, 4, 8, 16),
    sample: int = 1600,
    budget: float = 1.03,
    temp_dir: str | os.PathLike[str] | None = None,
) -> tuple[int, list[tuple[int, float, int]]]:
    """Choose the FBZC frame size for the GPU-decoded image columns, measured.

    `sample` rows are primed at each candidate frame size and `pipe` is run on each. nvCOMP
    parallelises over frames: too large starves the GPU, too small adds per-frame cost; the best
    depends on the GPU and the image size. Every column the pipeline reads is primed, FBZC ones at
    each candidate. The choice is the fastest within `budget` x the smallest bytes.

    Args:
        pipe: The pipeline to run on each primed dataset.
        specs: `plan_prime`'s transcodes.
        candidates: Frame sizes to try, in KiB.
        sample: Dataset rows primed per candidate.
        budget: Bytes allowed, as a multiple of the smallest candidate's.
        temp_dir: Scratch directory (default: the system temp directory).

    Returns:
        `(KiB, [(KiB, images/s, bytes)])`: the chosen frame size and the measurements.
    """
    temp_dir = None if temp_dir is None else path_str(temp_dir)
    import tempfile

    from forebay.tuning import measure

    # Dataset rows: epoch_samples counts uses.
    n = _dataset_rows(pipe)
    rows = sorted(set(np.linspace(0, n - 1, min(sample, n)).round().astype(int).tolist()))
    work = tempfile.mkdtemp(prefix="forebay-frames-", dir=temp_dir)
    table: list[tuple[int, float, int]] = []
    try:
        for kb in candidates:
            out = os.path.join(work, f"f{kb}")
            # Every column the pipeline reads (pairs, stereo, multi-camera: all FBZC columns at kb).
            tr = {
                c: (
                    replace(sp, chunk_kb=kb)
                    if isinstance(sp, writer.Image) and sp.codec is Codec.FBZC
                    else sp
                )
                for c, sp in specs.items()
            }
            r = prime(
                pipe.plan.dataset,
                out,
                rows=rows,
                columns=_read_columns(pipe),
                transcode=tr,
                temp_dir=temp_dir,
                sources=pipe._sources,
            )
            p = _for_measuring(primed_pipeline(pipe, out, codec=Codec.FBZC))
            steps = max(4, len(rows) // pipe.plan.local_batch_size)
            rate = max(
                measure(p, None, batches=max(2, steps - 4), warmup=min(4, steps // 2))[0]
                for _ in range(2)
            )
            table.append((kb, rate, r.out_bytes))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    small = min(t[2] for t in table)
    ok = [t for t in table if t[2] <= budget * small] or table
    return max(ok, key=lambda t: t[1])[0], table


def _dataset_rows(pipe: "Pipeline") -> int:
    """The source dataset's row count (epoch_samples counts uses)."""
    return int(pipe._attributes().rows)


def _page_cache_bytes() -> int | None:
    from forebay.host import available_ram_bytes

    return available_ram_bytes() or None


def choose_codec(
    pipe: "Pipeline",
    *,
    candidates: Sequence[Codec] = (Codec.JPEG, Codec.FBZC),
    sample: int = 4096,
    batches: int = 30,
    temp_dir: str | os.PathLike[str] | None = None,
    dataset_dir: str | os.PathLike[str] | None = None,
    endpoint: str | None = None,
) -> tuple[Codec, list[tuple[Codec, float, float]]]:
    """Choose the image codec for `prime_for`, measured here and, for a remote output, on its store.

    `sample` rows are primed in each candidate and `pipe` is run on each. GPU FBZC decompression vs
    CPU / GPU JPEG decode: which is faster depends on the GPU, the cores and the image sizes. On an
    8 GB RTX 2060 SUPER with 12 cores, ImageNet random crops ran 11.9k/s from JPEG and 6.3k/s from
    FBZC. When `dataset_dir` is on a remote store, the samples are written there (under
    `<dataset_dir>/_forebay/prime/codec-sample/`, deleted afterwards) and read back from it, so a
    codec's bytes cost what the store charges for them: FBZC is several times JPEG's size, and
    measured on local disk it was chosen for an S3 output that it made 2.5 times slower to read. The
    choice is the fastest; the smaller one within 3%.

    Args:
        pipe: The pipeline to run on each primed dataset.
        candidates: Codecs to try.
        sample: Dataset rows primed per candidate.
        batches: Batches measured per candidate.
        temp_dir: Scratch directory (default: the system temp directory).
        dataset_dir: The prime's output. On a remote store (`s3://`, `http(s)://`), the samples
            are measured there.
        endpoint: The store's endpoint override, for a remote `dataset_dir`.

    Returns:
        `(codec, [(codec, images/s, bytes per row)])`: the chosen codec and the measurements.
    """
    temp_dir = None if temp_dir is None else path_str(temp_dir)
    dataset_dir = None if dataset_dir is None else path_str(dataset_dir)
    import tempfile
    import uuid

    from forebay import _table
    from forebay.tuning import measure

    # Dataset rows: epoch_samples counts uses.
    n = _dataset_rows(pipe)
    rows = sorted(set(np.linspace(0, n - 1, min(sample, n)).round().astype(int).tolist()))
    remote = (
        dataset_dir is not None and "://" in dataset_dir and not dataset_dir.startswith("file://")
    )
    if remote:
        assert dataset_dir is not None
        work = f"{dataset_dir.rstrip('/')}/_forebay/prime/codec-sample/{uuid.uuid4().hex[:12]}"
    else:
        work = tempfile.mkdtemp(prefix="forebay-codec-", dir=temp_dir)
    table: list[tuple[Codec, float, float]] = []
    try:
        for codec in candidates:
            specs, _, _ = plan_prime(pipe, codec)
            dest = f"{work}/{codec.value}" if remote else os.path.join(work, codec.value)
            r = prime(
                pipe.plan.dataset,
                dest,
                rows=rows,
                columns=_read_columns(pipe),
                transcode=specs,
                temp_dir=temp_dir,
                sources=pipe._sources,
                endpoint=endpoint if remote else None,
            )
            p = primed_pipeline(pipe, dest, codec=codec, endpoint=endpoint if remote else None)
            p = _for_measuring(p)
            rate = max(
                measure(p, None, batches=batches, warmup=5, min_seconds=2.0)[0] for _ in range(2)
            )
            table.append((codec, rate, r.out_bytes / len(rows)))
    finally:
        if remote:
            for key, _ in _table.listing(work, endpoint):
                _table.delete(f"{work}/{key}", endpoint)
        else:
            shutil.rmtree(work, ignore_errors=True)
    best = max(t[1] for t in table)
    ok = [t for t in table if t[1] >= best / 1.03]
    return min(ok, key=lambda t: t[2])[0], table


def prime_for(
    pipe: "Pipeline",
    dataset_dir: str | os.PathLike[str],
    *,
    codec: Codec | None = None,
    verify: int = 16,
    frames: int | None = None,
    store: PrimeStore = PrimeStore.COMPACT,
    _shard_only: bool = False,
    **kw: Unpack[PrimeKwargs],
) -> PrimeReport:
    """Write a copy of the dataset that is laid out and encoded for one pipeline.

    ```python
    report = forebay.priming.prime_for(pipe, "data/primed")
    fast = report.pipeline  # the same pipeline, reading the copy
    ```

    Rows are stored in the order the pipeline reads them, and images and videos at the resolution it
    needs. Where several formats are possible, forebay measures which one is faster on this machine.

    Prime before a long run, when [`Pipeline.explain`][forebay.Pipeline.explain] shows that
    decoding or small reads hold training back. The copy suits only pipelines with the same output
    size and crops. See [Priming](../concepts/priming.md).

    Args:
        pipe: The pipeline to prime for.
        dataset_dir: The directory, or `s3://` prefix, to write to.
        codec: The image format. With nvCOMP, `None` measures FBZC against PNG for lossless
            sources or JPEG for lossy ones. Without nvCOMP it uses PNG or JPEG respectively.
            The images of conversations are stored as JPEG if the source is
            lossy, and otherwise as PNG.
        verify: How many rows to compare with the source, as for [`forebay.prime`][forebay.prime].
            If the pipeline has no random crops, its output is also compared before and after. A
            failure withdraws the new version. 0 skips this.
        frames: For FBZC, the size of each separately compressed frame, in KiB. `None` measures the
            best one for this GPU.
        store: `PrimeStore.COMPACT` stores encoded images. `OUTPUT` stores the decoded and resized
            images, which need no decoding but take about 2.5 times the space of FBZC. It needs a
            pipeline without random crops, and a resize with `Interpolation.AREA`.
        **kw: Other arguments of [`forebay.prime`][forebay.prime], such as `dry_run`, `rows` or
            `workers`. By default, only the columns that the pipeline reads are copied.

    Returns:
        The report. Its `pipeline` reads the copy, and its `notes` explain the choices.

    Raises:
        VerifyFailed: The primed data does not match the source. The output keeps its previous
            version.
        TypeError: An option has the wrong type.
        ValueError: `store` is `OUTPUT` for a pipeline that does not support it."""
    dataset_dir = path_str(dataset_dir)
    dataset_dir = location(dataset_dir)
    from forebay import _nvcomp_path

    store = PrimeStore.of(store, "prime_for(store=)")
    if codec is not None:
        codec = Codec.of_any(codec, "prime_for(codec=)", (Codec.JPEG, Codec.FBZC, Codec.PNG))
    if frames is not None and not isinstance(frames, int):
        raise TypeError(f"prime_for(frames=): KiB (an int) or None (measured) (got {frames!r})")
    if kw.get("temp_dir") is None and "://" not in dataset_dir:
        # Sample primes and manifests next to the output, not the system temp (often RAM: tmpfs).
        kw["temp_dir"] = os.path.join(os.path.dirname(os.path.abspath(dataset_dir)), ".forebay-tmp")
        os.makedirs(kw["temp_dir"], exist_ok=True)
    pre: list[str] = []
    rgb8_images = [x for x in _pictures(pipe) if _is_rgb8(x)]
    if codec is not None and _pictures(pipe) and not rgb8_images:
        raise ValueError(
            f"prime_for(codec={codec}): non-RGB8 Pixels columns cannot be transcoded "
            "(image transcoding only supports 8-bit RGB); pass codec=None to keep them as stored"
        )
    if codec is None and store is PrimeStore.COMPACT and rgb8_images and _nvcomp_path() is not None:
        # Only offer JPEG when every source is already lossy. Small PNGs can beat GPU decoding.
        lossy = _lossy_columns(pipe)
        other = Codec.JPEG if all(x.column in lossy for x in rgb8_images) else Codec.PNG
        codec, table = choose_codec(
            pipe,
            candidates=(other, Codec.FBZC),
            temp_dir=kw.get("temp_dir"),
            dataset_dir=dataset_dir,
            endpoint=kw.get("endpoint"),
        )
        # Dataset rows: epoch_samples counts uses.
        n = _dataset_rows(pipe)
        cache = _page_cache_bytes()
        pre.append(
            "image codec measured: "
            + ", ".join(
                f"{c.name} {r:.0f}/s {b / 1e3:.0f} KB/row (~{b * n / 1e9:.1f} GB"
                + (
                    f", {'fits' if b * n < 0.8 * cache else 'exceeds'} page cache "
                    f"{cache / 1e9:.0f} GB"
                    if cache
                    else ""
                )
                + ")"
                for c, r, b in table
            )
            + f" -> {codec.name}"
        )
    specs, lane, notes = plan_prime(pipe, codec, store)
    notes = pre + notes
    fz = [c for c, sp in specs.items() if isinstance(sp, writer.Image) and sp.codec is Codec.FBZC]
    if fz:
        if frames is None:
            kb, frame_table = choose_frames(pipe, specs, temp_dir=kw.get("temp_dir"))
            notes.append(
                f"{', '.join(fz)}: FBZC frames {kb} KiB, measured: "
                + ", ".join(f"{k} KiB {r:.0f}/s {b / 1e6:.0f} MB" for k, r, b in frame_table)
            )
        else:
            kb = int(frames)
        for c in fz:
            sp = specs[c]
            assert isinstance(sp, writer.Image)
            specs[c] = replace(sp, chunk_kb=kb)
    if kw.get("columns") is None:
        # A column the pipeline skips would sit between every primed row's bytes.
        read = _read_columns(pipe)
        if read is not None:
            kw["columns"] = read
    kw.setdefault("group_rows", _group_rows_for(pipe))
    rep = prime(
        pipe.plan.dataset,
        dataset_dir,
        order=pipe,
        transcode=specs,
        sources=pipe._sources,
        verify=verify,
        _shard_only=_shard_only,
        **kw,
    )
    if _shard_only:
        rep.notes = pre + notes
        return rep
    if kw.get("dry_run"):
        rep.notes = notes
        return rep
    # (this call's version, withdrawn if the loader check fails or cannot run)
    published = M.manifest_path(location(dataset_dir).rstrip("/") + "/_forebay", kw.get("endpoint"))
    try:
        rep.pipeline = primed_pipeline(
            pipe, dataset_dir, codec=codec, endpoint=kw.get("endpoint"), store=store
        )
        failed = _check_loader(pipe, rep, specs, store, verify) if verify else None
    except BaseException:
        if verify:
            M.withdraw(published, kw.get("endpoint"))
        raise
    if failed:
        M.withdraw(published, kw.get("endpoint"))
        raise errors.VerifyFailed(rep, failed, published)
    if rep.pipeline._prime_plan is not None:
        notes.append(describe_prime_plan(rep.pipeline._prime_plan))
    rep.notes = notes
    return rep


def _check_loader(
    pipe: "Pipeline",
    rep: PrimeReport,
    specs: "Mapping[str, writer.Image | Video]",
    store: PrimeStore,
    k: int,
) -> list[str]:
    """Compare the training loader's output on the source with the primed pipeline's.

    For `k` sampled rows. Deterministic image engines only (a random crop draws differently on
    each); flips are off for the check. Both pipelines run on the training pipeline's device, rows
    matched by their source row. The result goes into `rep.verify[column]` as `loader_rows`,
    `loader_max_abs`, `loader_mean_abs` (on the 0-255 scale) and, for a lossy codec, `loader_psnr`.
    The engine's output must be byte-identical for `store=OUTPUT` and for lossless codecs with an
    area resize; a lossy codec must stay above 30 dB.

    Returns:
        The columns that failed."""
    import forebay

    primed = rep.pipeline
    assert primed is not None
    lanes = [im for im in _pictures(pipe) if _lane_geometry(im) is not None]
    if not lanes:
        return []
    src_of = forebay.source_rows(primed)
    pick = sorted(
        set(np.linspace(0, len(src_of) - 1, min(k, len(src_of))).round().astype(int).tolist())
    )
    want_rows = [int(src_of[i]) for i in pick]
    batch = max(1, min(len(pick), 32))

    def strip(p: "Pipeline", rows: Sequence[int]) -> "Pipeline":
        plan = replace(
            p.plan,
            global_batch_size=batch,
            seed=0,
            shuffle=Shuffle.NONE,
            rows=list(rows),
            weights=None,
            where=None,
            epoch_size=None,
            units=forebay.Rows(),
            batching=None,
            order=None,
            last=forebay.Last.PARTIAL,
            world_size=1,
            rank=0,
        )
        im = replace(p._image, flip=False) if p._image is not None else None
        more = tuple(replace(m, flip=False) for m in p._more_images)
        return replace(
            p,
            plan=plan,
            _image=im,
            _more_images=more,
            _maps=(),
            _video=None,
            _more_videos=(),
            _audio=None,
            _patches=None,
            _python=None,
            _decoders=(),
            _prime_plan=None,
            _devices=(),
            _start_step=0,
            _units=None,
        )

    def collect(
        p: "Pipeline", n: int, keys: Sequence[str], rows_of: "NDArray"
    ) -> dict[str, dict[int, NDArray]]:
        out: dict[str, dict[int, NDArray]] = {c: {} for c in keys}
        it = p.to_numpy(device=pipe._device).steps()
        try:
            got = 0
            for _step, b in it:
                rows = np.asarray(b["row"]).tolist()
                for c in keys:
                    v = b[p._key_of(c)]
                    a = np.asarray(v.cpu() if hasattr(v, "cpu") else v)
                    for j, r in enumerate(rows):
                        out[c][int(rows_of[r])] = a[j]
                got += len(rows)
                if got >= n:
                    break
        finally:
            it.close()
        return out

    keys = [im.key for im in lanes]
    a = collect(strip(pipe, want_rows), len(pick), keys, np.arange(len(forebay.source_rows(pipe))))
    b = collect(strip(primed, pick), len(pick), keys, src_of)
    failed: list[str] = []
    rep.verify = rep.verify or {}
    for im, key in zip(lanes, keys):
        rows = sorted(set(a[key]) & set(b[key]))
        d = (
            np.concatenate(
                [
                    np.abs(a[key][r].astype(np.int64) - b[key][r].astype(np.int64)).ravel()
                    for r in rows
                ]
            )
            if rows
            else np.zeros(1, np.int64)
        )
        sp = specs.get(im.column)
        exact = store is PrimeStore.OUTPUT or (
            isinstance(sp, writer.Image) and sp.lossless and im.interpolation is Interpolation.AREA
        )
        v = rep.verify.setdefault(im.column, {"rows": 0, "mode": "loader", "ok": True})
        v.update(
            loader_rows=len(rows), loader_max_abs=int(d.max()), loader_mean_abs=float(d.mean())
        )
        ok = len(rows) == len(pick)
        if exact:
            ok &= int(d.max()) == 0
        elif isinstance(sp, writer.Image) and not sp.lossless:
            psnr = float(
                10 * np.log10(255.0**2 / max(float(np.mean(d.astype(np.float64) ** 2)), 1e-12))
            )
            v["loader_psnr"] = psnr
            ok &= psnr > 30.0
        v["ok"] = bool(v["ok"] and ok)
        if not v["ok"]:
            failed.append(im.column)
    return failed


@dataclass(frozen=True)
class Shard:
    """One task of a prime that runs on several machines. Pass it to [`run`][forebay.priming.run].

    Most tasks write one file of the primed dataset. With two passes, earlier tasks prepare the data
    for them.

    Attributes:
        dataset_dir: The primed dataset's location.
        index: The task's number.
        first_row: The first row it writes.
        rows: The number of rows it writes.
        fingerprint: Identifies the prime that the task belongs to.
        gpu: Whether the task needs a GPU, to encode video.
        endpoint: The URL of an S3-compatible service.
        stage: Whether the task prepares data for others, in a prime with two passes. It writes no
            rows itself."""

    dataset_dir: str
    index: int
    first_row: int
    rows: int
    fingerprint: str
    gpu: bool = False
    endpoint: str | None = None
    stage: bool = False


def _shard_list(spec: _shards.Spec, only: set[int] | None = None) -> list[Shard]:
    from forebay.writer import Video
    from forebay.options import Encoder

    gpu = any(isinstance(v, Video) and v.encoder is Encoder.NVENC for v in spec.transcode.values())
    return [
        Shard(
            spec.out,
            i,
            int(spec.s_first[i]),
            int(spec.s_rows[i]),
            spec.fingerprint,
            gpu and spec.passes == 1,
            spec.endpoint,
        )
        for i in range(spec.shards)
        if only is None or i in only
    ]


def _stage_list(spec: _shards.Spec, only: set[int]) -> list[Shard]:
    from forebay.writer import Video
    from forebay.options import Encoder

    gpu = any(isinstance(v, Video) and v.encoder is Encoder.NVENC for v in spec.transcode.values())
    return [
        Shard(spec.out, j, 0, 0, spec.fingerprint, gpu, spec.endpoint, stage=True)
        for j in range(spec.stages)
        if j in only
    ]


def _choose_passes(spec: _shards.Spec) -> int:
    """Choose one pass or two from what the source's reads cost, measured on it.

    One pass reads each shard's blobs where they are: its merged ranges (`_shards._read_blobs`) each
    pay the store's latency. Two passes read the source in storage order, but write the transcoded
    blobs once more and read them back. Five tiny reads measure the latency and one of 8 MiB the
    bandwidth; two passes win when the latency of the scattered reads exceeds the extra traffic's
    time. A local source is always one pass."""
    import time

    remote = [
        o
        for o in spec.objects[:1]
        if "://" in _obj_uri(spec.src_uri, o)
        and not _obj_uri(spec.src_uri, o).startswith("file://")
    ]
    real = np.flatnonzero(spec.b_vu < 0)
    if not remote or len(real) < 2:
        return 1
    uri = _obj_uri(spec.src_uri, remote[0])
    size = int(spec.b_off[real].max() + spec.b_len[real].max())
    lat = []
    for _ in range(5):
        t = time.perf_counter()
        _table.get_range(uri, 0, 1, spec.endpoint)
        lat.append(time.perf_counter() - t)
    latency = float(np.median(lat))
    n = min(8 << 20, size)
    t = time.perf_counter()
    _table.get_range(uri, 0, n, spec.endpoint)
    bandwidth = n / max(time.perf_counter() - t - latency, 1e-6)

    # Ranged reads: one pass merges each shard's blobs in source order; staging reads all in order.
    def runs(us: I64) -> int:
        o, a = spec.b_obj[us], spec.b_off[us]
        order = np.lexsort((a, o))
        o, a, e = o[order], a[order], (a + spec.b_len[us])[order]
        new = (o[1:] != o[:-1]) | (a[1:] - e[:-1] > _shards.MERGE_GAP)
        return int(new.sum()) + 1

    one = sum(
        runs(real[(real >= spec.s_u0[i]) & (real < spec.s_u1[i])])
        for i in range(spec.shards)
        if spec.s_u1[i] > spec.s_u0[i]
    )
    staged = runs(real)
    conc = _shards.READ_THREADS
    t_one = one * latency / conc
    t_two = staged * latency / conc + 2 * float(spec.b_len[real].sum()) / bandwidth
    return 2 if t_one > t_two else 1


def shard(
    source: "Pipeline | Dataset | Pack", dataset_dir: str | os.PathLike[str], **kw: Any
) -> list[Shard]:
    """Split a prime into tasks that several machines can run.

    ```python
    # On one machine: plan the prime.
    forebay.priming.shard(pipe, "s3://lake/primed")

    # Run the tasks with any scheduler, here Ray (two passes take two rounds).
    while todo := forebay.priming.pending("s3://lake/primed"):
        ray.get([run.remote(task) for task in todo])

    # On one machine: publish the dataset.
    forebay.priming.commit("s3://lake/primed")
    ```

    On a single machine, [`prime`][forebay.prime] and [`prime_for`][forebay.priming.prime_for] do
    all of this.

    Args:
        source: A pipeline, to prime as `prime_for` does, or a dataset, to prime as `forebay.prime`
            does.
        dataset_dir: The directory, or `s3://` prefix, to write to. The plan is saved there, so the
            other steps need only this.
        **kw: Further arguments for `prime_for` or `forebay.prime`, such as `codec`, `columns` or
            `file_mb`.

    Returns:
        The tasks that can run first."""
    dataset_dir = path_str(dataset_dir)
    from forebay import Pipeline

    if isinstance(source, Pipeline):
        prime_for(source, dataset_dir, verify=0, _shard_only=True, **kw)
        ds: Any = source.plan.dataset
    else:
        prime(source, dataset_dir, _shard_only=True, **kw)
        ds = source
    return pending(dataset_dir, endpoint=kw.get("endpoint") or getattr(ds, "endpoint", None))


def pending(dataset_dir: str | os.PathLike[str], *, endpoint: str | None = None) -> list[Shard]:
    """Return the tasks that can run now, for a prime started with [`shard`][forebay.priming.shard].

    The tasks can run at the same time. With two passes, call this again after the first round. An
    empty list means that [`commit`][forebay.priming.commit] can run.

    Args:
        dataset_dir: The primed dataset's location.
        endpoint: The URL of an S3-compatible service.

    Returns:
        The tasks."""
    dataset_dir = path_str(dataset_dir)
    spec = _shards.load(_out_uri(dataset_dir), endpoint)
    done = _shards.done_shards(spec)
    if spec.stages and len(done) < spec.shards:
        staged = _shards.done_stages(spec)
        if len(staged) < spec.stages:
            return _stage_list(spec, {j for j in range(spec.stages) if j not in staged})
    return _shard_list(spec, {i for i in range(spec.shards) if i not in done})


def run(
    shard: Shard, *, workers: int | None = None, temp_dir: str | os.PathLike[str] | None = None
) -> int:
    """Run one task of a prime.

    It is safe to run a task again. If it was already done, nothing happens.

    Args:
        shard: The task, from [`shard`][forebay.priming.shard] or
            [`pending`][forebay.priming.pending].
        workers: The number of threads that re-encode.
        temp_dir: A directory for temporary files.

    Returns:
        The number of bytes written, or 0 if the task was already done.

    Raises:
        ValueError: The task belongs to an earlier prime of the same output.
        RuntimeError: A task of the second pass ran before the first pass was complete, or a source
            file changed."""
    # Its own slice of the plan.
    temp_dir = None if temp_dir is None else path_str(temp_dir)
    spec = _shards.load_task(shard.dataset_dir, shard.endpoint, shard.index, shard.stage)
    if spec.fingerprint != shard.fingerprint:
        raise ValueError(
            f"shard {shard.index} is from another prime of {shard.dataset_dir} (re-shard)"
        )
    if shard.stage:
        if _shards.stage_done(spec, shard.index):
            return 0
        return _shards.run_stage(spec, shard.index, workers, temp_dir)
    # Its own two objects: a retry costs the same at any shard count.
    if _shards.shard_done(spec, shard.index):
        return 0
    if spec.stages and len(_shards.done_stages(spec)) < spec.stages:
        raise RuntimeError(
            f"shard {shard.index}: the staging tasks of {shard.dataset_dir} have not all run "
            "(forebay.priming.pending lists them)"
        )
    return _shards.run_shard(spec, shard.index, workers, temp_dir)


def commit(dataset_dir: str | os.PathLike[str], *, endpoint: str | None = None) -> "Dataset":
    """Publish a primed dataset, once all of its tasks have run.

    It first checks that every file is complete and that the source has not changed. Until it
    finishes, readers see the previous version of the dataset.

    Args:
        dataset_dir: The primed dataset's location.
        endpoint: The URL of an S3-compatible service.

    Returns:
        The primed dataset.

    Raises:
        RuntimeError: Tasks have not run, a file is missing or incomplete, or a source file changed.
            [`pending`][forebay.priming.pending] lists the tasks to run again."""
    dataset_dir = path_str(dataset_dir)
    from forebay import Dataset

    spec = _shards.load(_out_uri(dataset_dir), endpoint, cached=False)
    _shards.commit_spec(spec)
    return Dataset(spec.out, endpoint=spec.endpoint)


def _out_uri(out: str) -> str:
    out = location(out)
    return out if "://" in out else os.path.abspath(out)


MIN_DIVERSITY = 0.97
"""Label diversity a block plan for a primed dataset must keep.

Distinct labels per batch vs i.i.d. sampling."""


def _mem_available_mb() -> int:
    from forebay.host import available_ram_bytes

    return available_ram_bytes() // (1 << 20) or 8192


def block_plan(
    pipe: "Pipeline", min_diversity: float = MIN_DIVERSITY
) -> "tuple[StorageWindow, TradeoffRow] | None":
    """Choose a window plan that reads `pipe`'s primed dataset in whole blocks, or keep its plan.

    A primed dataset is laid out for its pipeline, and reading it item by item wastes that layout:
    on the zoo's primes, item reads cost 0.95 to 1.0 GET requests per image, where whole blocks need
    0.01 to 0.17. With `reuse=1`, every sample is still used exactly once per epoch. Only the order
    changes: blocks are read in a fresh random order each epoch, and items are shuffled within a
    resident pool, so a batch mixes fewer distant rows.

    The candidates are compared with `Pipeline.tradeoffs`, without reading data. The choice is the
    candidate with the fewest GET requests per sample whose label diversity stays at least
    `min_diversity` of independent sampling in every window `Pipeline.diversity` plans, through the
    first epochs and across the ranks. A dataset without labels gives no way to judge mixing, so it
    gets the smallest pool that holds at least 8 blocks; primes are laid out in shuffled order, so
    small pools still mix. Pools are sized to the available memory, because the arena of four pools
    stays resident (CLIP's 1 GB pool held about 5 GB), and a block plan must at least halve the
    requests to be chosen.

    Args:
        pipe: The pipeline reading the primed dataset.
        min_diversity: The label diversity the plan must keep, as a share of independent sampling.

    Returns:
        `(window, row)`: the window and its row of the `Tradeoffs` comparison. `None` when the
        pipeline already has a window plan or a rule, draws its steps' rows (`RandomRows`) or
        sizes (`RandomSize`), reads video, patches, audio, decoded columns or Python samples, or no
        block plan qualifies.
    """
    import forebay
    from forebay._sets import drawn
    from forebay.tradeoffs import tradeoffs

    if pipe.plan._window is not None or pipe.plan._rule is not None or drawn(pipe.plan):
        return None
    if (
        any(getattr(pipe, a, None) is not None for a in ("_video", "_patches", "_audio", "_python"))
        or pipe._decoders
    ):
        return None
    # The arena holds four pools: cap them at a quarter of available memory (RAFT hit 12 GB).
    avail_mb = _mem_available_mb()
    pools = [pool for pool in (32, 64, 128, 256, 512, 1024) if 4 * pool <= max(avail_mb // 4, 256)]
    cands = [
        {"shuffle": forebay.StorageWindow(reuse=1, pool_mb=pool, block_mb=block)}
        for pool in pools
        for block in (2, 8, 16)
    ]
    rows = tradeoffs(pipe, cands, steps=200)
    # Blocks must at least halve the requests, judged by the worst window on any rank.
    ok = [
        r
        for r in rows
        if (r["diversity_min"] is None or r["diversity_min"] >= min_diversity)
        and r["gets_per_sample"] <= 0.5
    ]
    if not ok:
        return None
    # No labels to judge mixing: the least memory, then fewest GETs.
    if all(r["diversity_min"] is None for r in ok):
        w8 = [
            r
            for r in ok
            if r["overrides"]["shuffle"].pool_mb >= 8 * r["overrides"]["shuffle"].block_mb
        ] or ok
        best = min(w8, key=lambda r: (r["overrides"]["shuffle"].pool_mb, r["gets_per_sample"]))
    else:
        best = min(ok, key=lambda r: (r["gets_per_sample"], -(r["diversity_min"] or 0)))
    return best["overrides"]["shuffle"], best


def describe_prime_plan(bp: "tuple[StorageWindow | None, TradeoffRow, Mapping[str, float]]") -> str:
    """Describe `primed_pipeline`'s read-plan choice in one line (`prime_for` notes).

    Args:
        bp: The choice, as stored in the primed pipeline's `_prime_plan`: the `StorageWindow` (or
            `None` for item reads), its `Tradeoffs` row, and the measured samples/s per plan (empty
            if not measured).
    """
    w, row, rates = bp
    div = "n/a (no labels)" if row["diversity"] is None else f"{row['diversity']:.3f} of i.i.d."
    meas = (
        (" measured here: items " + f"{rates['items']:.0f}/s, blocks {rates['blocks']:.0f}/s;")
        if rates
        else ""
    )
    if w is None:
        return (
            f"reads: item by item (~1 GET per sample) kept:{meas} blocks would need "
            f"{row['gets_per_sample']:.3f} GETs per sample (label diversity {div}): "
            "use reads=forebay.Reads.BLOCKS "
            "on object storage"
        )
    return (
        f"reads: block plan StorageWindow(reuse=1, pool_mb={w.pool_mb}, "
        f"block_mb={w.block_mb}):{meas} "
        f"{row['gets_per_sample']:.3f} GETs per sample, label diversity {div} "
        "(the order changes; each "
        "sample still once per epoch)"
    )


def primed_pipeline(
    pipe: "Pipeline",
    dataset_dir: str | os.PathLike[str],
    *,
    codec: Codec | None = None,
    endpoint: str | None = None,
    store: PrimeStore | None = None,
    reads: Reads = Reads.AUTO,
) -> "Pipeline":
    """Return `pipe` reading the dataset that `prime_for(pipe, dataset_dir)` wrote.

    Its engines switch to the primed encodings, as `plan_prime` decided.

    Args:
        pipe: The pipeline the primed dataset was made for.
        dataset_dir: The primed dataset.
        codec: The primed dataset's image codec. `None` reads it from the primed dataset's kinds.
        endpoint: The object-store endpoint of `dataset_dir`.
        store: The `forebay.options.PrimeStore` of the primed dataset. `None` reads it from the
            kinds, where raw image columns mean an output prime.
        reads: How to read the primed dataset when `pipe` has no window plan of its own.
            `forebay.Reads.BLOCKS` reads whole blocks, through `block_plan`'s window plan with
            reuse 1. `ITEMS` reads item by item. `AUTO` uses blocks on object storage, where
            requests dominate, and, for a local dataset, whichever of the two measures faster on
            this machine over about 2 x 40 batches: from the page cache, item reads cost little and
            can be the faster.

    Returns:
        The pipeline over the primed dataset.

    Raises:
        TypeError: `reads`, `store` or `codec` is a string.
    """
    dataset_dir = path_str(dataset_dir)
    import forebay
    from forebay.kinds import _kinds_at

    reads = Reads.of(reads, "primed_pipeline(reads=)")
    if store is not None:
        store = PrimeStore.of(store, "primed_pipeline(store=)")
    if codec is not None:
        codec = Codec.of_any(codec, "primed_pipeline(codec=)", (Codec.JPEG, Codec.FBZC, Codec.PNG))
    ks = _kinds_at(dataset_dir, endpoint)
    # Images primed to the image engine's output are stored RAW.
    if store is None:
        images = [x.column for x in _pictures(pipe)]
        store = (
            PrimeStore.OUTPUT
            if any(c in ks and ks[c].codec is Codec.RAW for c in images)
            else PrimeStore.COMPACT
        )
    if codec is None:
        # The primed dataset's own codec: plan_prime's default could differ and fail every item.
        cols = [x.column for x in _pictures(pipe)]
        got = {
            ks[c].codec
            for c in cols
            if c in ks and ks[c].codec in (Codec.JPEG, Codec.FBZC, Codec.PNG)
        }
        if len(got) == 1:
            codec = got.pop()
    _, lane, _ = plan_prime(pipe, codec, store)
    src = (
        forebay.Dataset(dataset_dir, endpoint=endpoint)
        if endpoint
        else forebay.Dataset(dataset_dir)
    )
    p2 = on_rows_of(pipe, src)
    if store is PrimeStore.OUTPUT:
        ims = [x for x in (p2._image, *p2._more_images) if x is not None]
        tensors = tuple(
            (m.column, DType.UINT8, list(lane[m.column]["tensor"]), False, On.CPU) for m in ims
        )
        return replace(p2, _image=None, _more_images=(), _tensors=p2._tensors + tensors)
    if p2._image is not None and p2._image.column in lane:
        p2 = replace(p2, _image=replace(p2._image, **lane[p2._image.column]))
    p2 = replace(
        p2, _more_images=tuple(replace(m, **lane.get(m.column, {})) for m in p2._more_images)
    )
    # (Shuffle.NONE reads storage order sequentially; a block plan would reorder it)
    if reads is not Reads.ITEMS and p2.plan.shuffle is not Shuffle.NONE:
        bp = block_plan(p2)
        if bp is not None:
            blocked = replace(p2, plan=replace(p2.plan, shuffle=bp[0]))
            remote = "://" in dataset_dir and not dataset_dir.startswith("file://")
            if reads is Reads.AUTO and not remote:
                from forebay.tuning import measure

                rates = {
                    "items": measure(_for_measuring(p2), p2._tuning, 40, 8, 2.0)[0],
                    "blocks": measure(_for_measuring(blocked), blocked._tuning, 40, 8, 2.0)[0],
                }
                if rates["items"] >= rates["blocks"]:
                    return replace(p2, _prime_plan=(None, bp[1], rates))
                return replace(blocked, _prime_plan=(bp[0], bp[1], rates))
            p2 = replace(blocked, _prime_plan=(bp[0], bp[1], {}))
    return p2


def _for_measuring(p: "Pipeline") -> "Pipeline":
    """`p` as a measurement should run it: on its output device.

    A pipeline without one yet (no `to_torch` call) that uses GPU-only image options (GPU resize or
    JPEG decode, GPU decompression, a GPU pool) runs on `cuda:0`, since it can only run on a GPU;
    any other runs as it is."""
    if p._device is not None:
        return p
    try:
        for im in (p._image, *p._more_images):
            if im is not None:
                p._check_cpu_image(im)
    except RuntimeError:
        return p.to_torch("cuda:0")
    return p
