"""Bake a dataset view into a Lance dataset laid out for how it is read.

The view is any forebay manifest: Lance, indexed files / shards / records, unions.

```python
report = fb.bake("sintel-index/", "sintel-baked/", order="scene",
                 transcode={"img1": fb.Image(fb.Codec.FBZC), "img2": fb.Image(fb.Codec.FBZC)})
report = fb.bake(src, "s3://bucket/imnet-baked", order=pipe, endpoint=E,
                 transcode={"image": fb.Image(fb.Codec.JPEG, short_side=320, quality=90)}, verify=64)
pipe = fb.Pipeline(fb.Plan(fb.Dataset("sintel-baked/"), ...)).image(column="img1", format=fb.ImageFormat.FBZC)
```

Layout: `OUT/blobs.lance` holds every unique blob once (a blob shared by rows, e.g. a Sintel frame used
by two pairs or one flow field used by the clean and final passes, is stored once), written in the
order rows are read (`order`: `fb.BakeOrder.STORAGE`, an attribute to group by (e.g. `"scene"`), row
indices, or a `Pipeline`: its epoch-0 first-use order), a row's columns next to each other, so one
range read brings a whole sample. `OUT/_forebay` is the logical manifest: the dataset's rows (in the
new order) pointing at those blobs, their scalar columns and kinds, and `source_row` (each row's row
in the original dataset: `forebay.source_rows` maps `batch["row"]` back for side tables keyed by it).
`OUT` may be local or `s3://` (`endpoint=`).

Transcodes per column, run on a worker pool: `fb.Image(codec, short_side / max_side, quality)` (JPEG /
PNG / FBZC, downscaled to training resolution: masks nearest and lossless only;
`fb.Image(fb.Codec.FBZC)`: exact, GPU-decodable), `fb.Video(gop, short_side, encoder)` (H.264 with a
measured GOP, see `forebay.gop`; its media index is rebuilt). Kinds and width / height (/ fps /
duration_s) scalars follow. `verify=K` decodes K sampled rows from the source and the bake and
compares them (bytes for untouched columns, pixels for lossless transcodes, PSNR for lossy ones):
`report.verify`. `dry_run=True` only returns the cost report (rows, unique blobs, bytes vs the
source, duplication).
"""
from __future__ import annotations

import concurrent.futures as cf
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import IO, TYPE_CHECKING, Any, TypeAlias, TypedDict, Unpack

import numpy as np

from forebay._typing import JSON, U8, I64, NDArray
from forebay.options import (BakeOrder, BakeStore, BlobFilter, Codec, Crop, DType, Gop, ImageFormat, Reads, Role,
                             Shuffle, check_option)
from forebay.tools import _manifest as M
from forebay._paths import location

if TYPE_CHECKING:
    import pyarrow as pa
    import pyarrow.fs as pafs

    from forebay import Dataset, Pack, Pipeline, Window, _Image
    from forebay._forebay import _IngestValue
    from forebay.gop import GopReport, PerVideoReport, Video
    from forebay.kinds import Kind
    from forebay.tradeoffs import TradeoffRow


@dataclass(frozen=True)
class Letterbox:
    """Geometry for `Image(geometry=)`: the lane's letterbox.

    The image is fitted inside `resize` (aspect kept) and centred on a black `out` canvas.

    Args:
        resize: `(h, w)` the image is fitted inside.
        out: `(h, w)` of the black canvas it is centred on.
    """
    resize: tuple[int, int]
    out: tuple[int, int]

    def size(self, h: int, w: int) -> tuple[int, int]:
        """Return the stored `(h, w)` of an `h` x `w` source image (parity of `out`, so centring offsets are whole pixels)."""
        (rh, rw), (oh, ow) = self.resize, self.out
        sc = min(rw / w, rh / h)
        return (rh if rh / h <= rw / w else _parity(h * sc, oh)), (rw if rw / w <= rh / h else _parity(w * sc, ow))


@dataclass(frozen=True)
class ShortSide:
    """Geometry for `Image(geometry=)`: the short side resized to `short` (aspect kept), then the centre `out` crop.

    Args:
        short: Length the short side is resized to.
        out: `(h, w)` of the centre crop.
    """
    short: int
    out: tuple[int, int]

    def size(self, h: int, w: int) -> tuple[int, int]:
        """Return the stored `(h, w)` of an `h` x `w` source image (parity of `out`, so centring offsets are whole pixels)."""
        n, (oh, ow) = self.short, self.out
        sc = n / min(h, w)
        return (n if h <= w else _parity(h * sc, oh)), (n if w < h else _parity(w * sc, ow))


@dataclass(frozen=True)
class Squash:
    """Geometry for `Image(geometry=)`: resized to exactly `resize` (aspect not kept), then the centre `out` crop.

    Args:
        resize: `(h, w)` the image is resized to.
        out: `(h, w)` of the centre crop.
    """
    resize: tuple[int, int]
    out: tuple[int, int]

    def size(self, h: int, w: int) -> tuple[int, int]:
        """Return the stored `(h, w)`: `resize`, whatever the source size."""
        return self.resize


@dataclass(frozen=True)
class Whole:
    """Geometry for `Image(geometry=)`: the whole image resized to `out` (no crop).

    Args:
        out: `(h, w)` the image is resized to.
    """
    out: tuple[int, int]

    def size(self, h: int, w: int) -> tuple[int, int]:
        """Return the stored `(h, w)`: `out`, whatever the source size."""
        return self.out


GEOMETRIES = (Letterbox, ShortSide, Squash, Whole)
Geometry: TypeAlias = Letterbox | ShortSide | Squash | Whole


@dataclass(frozen=True)
class Image:
    """An image transcode for [`fb.bake`][forebay.bake].

    Images are scaled (area interpolation; masks nearest) so the short side is at most `short_side`
    and the long side at most `max_side` (never upscaled), then encoded with `codec`.

    ```python
    fb.Image(fb.Codec.JPEG, short_side=320, quality=90)
    fb.Image(fb.Codec.FBZC)    # lossless, GPU-decodable
    ```

    Args:
        codec: `fb.Codec.JPEG` (lossy), `PNG` or `FBZC` (lossless; masks: PNG only), or `RAW`
            (a deterministic lane's output tensor; needs `geometry`, which `bake_for` sets).
        short_side: Scale so the short side is at most this (`None`: no limit).
        max_side: Scale so the long side is at most this (`None`: no limit).
        quality: JPEG quality.
        workers: Transcode worker threads.
        chunk_kb: FBZC: bytes per independent zstd frame (KiB). Smaller frames give a GPU
            decompressor (nvCOMP) more parallel work per image; larger ones compress slightly better.
        geometry: A deterministic image lane's resize, done here instead (`fb.bake_for` sets it):
            `Letterbox`, `ShortSide`, `Squash` or `Whole`. Each image is stored at the size the lane
            would resize it to, with dimensions of the output's parity so the lane's centring offsets
            are whole pixels; the lane then copies pixels 1:1.

    Raises:
        TypeError: `codec` is not a `fb.Codec` (for example a string), or `geometry` is not one of
            the four geometries.
        ValueError: `codec` is `RAW` without `geometry`.
    """

    codec: Codec = Codec.JPEG
    short_side: int | None = None
    max_side: int | None = None
    quality: int = 90
    workers: int = 8
    chunk_kb: int = 8
    geometry: Geometry | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "codec", Codec.of_any(self.codec, "fb.Image(codec=)",
                                                       (Codec.JPEG, Codec.PNG, Codec.FBZC, Codec.RAW)))
        if self.geometry is not None and not isinstance(self.geometry, GEOMETRIES):
            raise TypeError("fb.Image(geometry=): forebay.bake Letterbox, ShortSide, Squash or Whole "
                            f"(got {self.geometry!r})")
        if self.codec is Codec.RAW and not self.geometry:
            raise ValueError("Image(fb.Codec.RAW) stores a deterministic lane's output: needs geometry (fb.bake_for sets it)")

    @property
    def lossless(self) -> bool:
        """Whether the codec is lossless (anything but JPEG)."""
        return self.codec is not Codec.JPEG

    def label(self) -> str:
        """Return a one-line description of the transcode (codec, quality, geometry, size limits)."""
        s = self.codec.value + (f" q{self.quality}" if self.codec is Codec.JPEG else "") + (
            f" as the lane resizes ({type(self.geometry).__name__})" if self.geometry else "") + (
            f" {self.chunk_kb} KiB frames" if self.codec is Codec.FBZC and self.chunk_kb != 8 else "")
        return s + (f" short side <= {self.short_side}" if self.short_side else "") + (
            f" long side <= {self.max_side}" if self.max_side else "")


LaneChange: TypeAlias = dict[str, Any]
"""Image lane fields that change when it reads a bake: `format` (`ImageFormat`) or `tensor` (the lane's output shape, `store=OUTPUT`); applied with `dataclasses.replace`, so the values are per field."""


class BakeKwargs(TypedDict, total=False):
    """`fb.bake`'s keyword arguments that `bake_for` passes through."""

    columns: Sequence[str]
    rows_per_file: int
    dry_run: bool
    endpoint: str
    manifest_bin: str
    rows: Iterable[int]
    tmpdir: str
    workers: int
    resume: bool
    commit_blobs: int


@dataclass
class BakeReport:
    """What `fb.bake` did (or, with `dry_run=True`, would do).

    Args:
        rows: Rows in the bake.
        columns: Blob columns baked.
        unique_blobs: Unique blobs written (a blob shared by rows is stored once).
        blob_refs: Blob references (rows x columns).
        source_bytes: Bytes the rows reference in the source, duplicates included.
        unique_bytes: Bytes of the unique blobs before transcodes.
        out_bytes: Bytes written, after transcodes (0 for a dry run).
        transcoded: Column to a description of its transcode.
        out: The output directory or prefix.
        gop: Video column to the report of the GOP choice (`GopReport` or `PerVideoReport`), when one
            was measured.
        pipeline: `bake_for`: the pipeline reading the bake.
        resumed_from: Unique blobs already written by an interrupted bake this one continued.
        notes: Remarks (what `bake_for` chose and why, annotation sets carried).
        verify: Column to its check, `{"rows", "mode", "ok", ...}` (`"psnr_mean"` and `"psnr_min"` for
            lossy columns); `None` when `verify` was 0.
    """
    rows: int
    columns: list[str]
    unique_blobs: int
    blob_refs: int
    source_bytes: int
    unique_bytes: int
    out_bytes: int = 0
    transcoded: dict[str, str] = field(default_factory=dict)
    out: str | None = None
    gop: "dict[str, GopReport | PerVideoReport] | None" = None
    pipeline: "Pipeline | None" = None
    resumed_from: int = 0
    notes: list[str] = field(default_factory=list)
    verify: dict[str, dict[str, int | str | bool | float]] | None = None

    def text(self) -> str:
        """Return the report as text: sharing, bytes before and after, transcodes, notes and verification."""
        def g(b: float) -> str:
            return f"{b / 2**30:.2f} GiB"

        s = (f"bake: {self.rows} rows x {self.columns}: {self.blob_refs} blob references -> {self.unique_blobs} unique "
             f"({self.blob_refs / max(self.unique_blobs, 1):.2f}x shared); referenced {g(self.source_bytes)}, unique "
             f"{g(self.unique_bytes)}")
        if self.out_bytes:
            s += f", written {g(self.out_bytes)} ({self.out_bytes / max(self.unique_bytes, 1):.2f}x of unique)"
        s += f"; transcoded {self.transcoded}" if self.transcoded else ""
        for x in self.notes:
            s += f"\n  {x}"
        for c, v in (self.verify or {}).items():
            extra = (f", PSNR mean {v['psnr_mean']:.1f} dB min {v['psnr_min']:.1f}" if "psnr_mean" in v else "")
            s += f"\nverify {c}: {v['rows']} rows, {v['mode']}: {'ok' if v['ok'] else 'FAILED'}{extra}"
        for c, r in (self.gop or {}).items():
            s += f"\n{c}: " + r.text()
        return s


def _order(rows_tbl: "pa.Table", order: "BakeOrder | str | Sequence[int] | NDArray", n: int) -> I64:
    if isinstance(order, (list, tuple, np.ndarray)):
        o = np.asarray(order, np.int64)
        if sorted(o.tolist()) != list(range(n)):
            raise ValueError("order: a permutation of the rows")
        return o
    if order is BakeOrder.STORAGE:
        return np.arange(n)
    if order is BakeOrder.PLAN:
        raise ValueError("order=fb.BakeOrder.PLAN: pass the Pipeline (order=pipe) whose epoch-0 order to bake")
    if isinstance(order, str):
        if any(order == o.value for o in BakeOrder) and order not in rows_tbl.column_names:
            BakeOrder.of(order, "bake(order=)")   # (raises, naming the member)
        col = rows_tbl.column(order).to_pylist()
        return np.asarray(sorted(range(n), key=lambda i: (str(col[i]), i)), np.int64)
    raise ValueError("order: fb.BakeOrder.STORAGE, an attribute name, row indices, or a Pipeline")


def _plan_order(pipe: "Pipeline", n: int) -> I64:
    """Rows in the order a pipeline's epoch 0 reads them (first use), then the never-used ones."""
    a, b = pipe.epoch_bounds(0)
    view = pipe.plan_view(steps=b - a, start=a)
    seen: set[int] = set()
    out: list[int] = []
    for r in view.samples["row"].tolist():
        if r not in seen:
            seen.add(r)
            out.append(r)
    out += [r for r in range(n) if r not in seen]
    return np.asarray(out, np.int64)


def _scale(h: int, w: int, spec: "Image") -> tuple[int, int]:
    s = 1.0
    if spec.short_side:
        s = min(s, spec.short_side / min(h, w))
    if spec.max_side:
        s = min(s, spec.max_side / max(h, w))
    return (h, w) if s >= 1.0 else (max(1, round(h * s)), max(1, round(w * s)))


def _decode_image(data: bytes, role: Role) -> NDArray:
    """Source pixels: RGB uint8 [H, W, 3] for images, the stored array for masks."""
    import cv2

    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED if role is Role.MASK else cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("image transcode: not a decodable image")
    return img if role is Role.MASK else np.ascontiguousarray(img[..., ::-1])


def _parity(x: float, like: int) -> int:
    """round(x) with the parity of `like` (centring offsets (n - like) / 2 stay whole)."""
    n = int(round(x))
    if (n - like) % 2:
        n += 1 if x > n else -1
    return max(n, 1)


def _resized(img: NDArray, spec: "Image", role: Role) -> NDArray:
    import cv2

    h, w = img.shape[:2]
    geometry = spec.geometry
    if geometry:
        nh, nw = geometry.size(h, w)
        if (nh, nw) == (h, w):
            return img
        return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_NEAREST if role is Role.MASK else cv2.INTER_AREA)
    nh, nw = _scale(h, w, spec)
    if (nh, nw) == (h, w):
        return img
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_NEAREST if role is Role.MASK else cv2.INTER_AREA)


def _encode_image(img: NDArray, spec: "Image", role: Role) -> bytes:
    import cv2

    from forebay import encode_blob

    if spec.codec is Codec.FBZC:
        if role is Role.MASK or img.ndim != 3:
            raise ValueError("fbzc transcode: RGB images only (masks: png)")
        return encode_blob(np.ascontiguousarray(img), filter=BlobFilter.RGB8, chunk=spec.chunk_kb << 10)
    if role is Role.MASK:
        if spec.codec is not Codec.PNG:
            raise ValueError("mask transcode: png only (lossless)")
        return cv2.imencode(".png", img)[1].tobytes()
    bgr = np.ascontiguousarray(img[..., ::-1])
    if spec.codec is Codec.PNG:
        return cv2.imencode(".png", bgr)[1].tobytes()
    return cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, spec.quality])[1].tobytes()


def _lane_output(img: NDArray, g: Geometry) -> U8:
    """Return the lane's output `uint8 [3, oh, ow]` from the image at the lane's resize size.

    Letterboxes are centred on black and centre crops cut, as the lane does (whole-pixel offsets)."""
    oh, ow = g.out
    h, w = img.shape[:2]
    out = np.zeros((oh, ow, 3), np.uint8)
    # Destination / source windows of the centred (oh, ow) view of the image.
    dy, dx = max(0, (oh - h) // 2), max(0, (ow - w) // 2)
    sy, sx = max(0, (h - oh) // 2), max(0, (w - ow) // 2)
    ch, cw = min(h, oh), min(w, ow)
    out[dy:dy + ch, dx:dx + cw] = img[sy:sy + ch, sx:sx + cw]
    return np.ascontiguousarray(out.transpose(2, 0, 1))


def _image_job(data: bytes, spec: Image, role: Role) -> tuple[bytes, dict[str, int]]:
    img = _resized(_decode_image(data, role), spec, role)
    if spec.codec is Codec.RAW:
        assert spec.geometry is not None  # (checked in Image.__post_init__)
        o = _lane_output(img, spec.geometry)
        return o.tobytes(), {"height": o.shape[1], "width": o.shape[2]}
    return _encode_image(img, spec, role), {"height": img.shape[0], "width": img.shape[1]}


def _storage_options(uri: str, endpoint: str | None) -> dict[str, str]:
    if not uri.startswith("s3://"):
        return {}
    so = {"aws_region": os.environ.get("AWS_REGION", os.environ.get("AWS_DEFAULT_REGION", "us-east-1"))}
    if endpoint:
        so["aws_endpoint"] = endpoint
        if endpoint.startswith("http://"):
            so["allow_http"] = "true"
    return so


def bake(src: "str | Dataset | Pack", out: str, order: "BakeOrder | str | Sequence[int] | NDArray | Pipeline" = BakeOrder.STORAGE,
         columns: Sequence[str] | None = None, transcode: "Mapping[str, Image | Video] | None" = None,
         rows_per_file: int = 4096, dry_run: bool = False, endpoint: str | None = None,
         manifest_bin: str | None = None, rows: Iterable[int] | None = None,
         tmpdir: str | None = None, verify: int = 0, workers: int | None = None, resume: bool = True,
         commit_blobs: int = 4096, _fail_after_commits: int | None = None) -> BakeReport:
    """Bake a dataset view into a Lance dataset laid out for how it is read.

    `OUT/blobs.lance` holds every unique blob once, written in the order rows are read, a row's
    columns next to each other, so one range read brings a whole sample. `OUT/_forebay` is the
    logical manifest: the rows in the new order, their scalar columns and kinds, and `source_row`
    (each row's row in the original dataset; `forebay.source_rows` maps `batch["row"]` back).
    Transcodes run on a worker pool. The bake is resumable: blobs are committed in groups of
    `commit_blobs`, and a rerun with the same inputs continues after the last commit.

    ```python
    report = fb.bake("sintel-index/", "sintel-baked/", order="scene",
                     transcode={"img1": fb.Image(fb.Codec.FBZC), "img2": fb.Image(fb.Codec.FBZC)})
    ```

    Args:
        src: The dataset to bake: a URI or `fb.Dataset` (or `Pack`).
        out: Output directory, or `s3://` prefix in the same endpoint.
        order: Row order of the bake: `fb.BakeOrder.STORAGE`, an attribute (column) name to group by
            (e.g. `"scene"`), a permutation of the row indices, or a `Pipeline` (its epoch-0
            first-use order).
        columns: Blob columns to bake (default: all of the source's).
        transcode: Column to `fb.Image` or `fb.Video` transcode. Columns not listed are copied
            byte for byte. A video column needs its `<column>_index` column; it is rebuilt.
        rows_per_file: Maximum rows per Lance data file.
        dry_run: Only return the cost report (rows, unique blobs, bytes vs the source, duplication);
            write nothing.
        endpoint: Object-store endpoint for `s3://` sources and outputs (default: the source's).
        manifest_bin: Path of `forebay-manifest` (default: found on `PATH`).
        rows: Bake only these dataset rows (in `order`). Default: all.
        tmpdir: Scratch directory for video encodes and manifests (default: the system temp
            directory).
        verify: Decode this many sampled rows from the source and the bake and compare them (bytes for
            untouched columns, pixels for lossless transcodes, PSNR for lossy ones); see
            `BakeReport.verify`. 0: skip.
        workers: Transcode pool size (default: the largest spec's `workers`).
        resume: Continue an interrupted bake with the same inputs; `False` starts over.
        commit_blobs: Unique blobs written per commit; the resume granularity.

    Returns:
        A `BakeReport`.

    Raises:
        TypeError: A `transcode` value is not an `fb.Image` or `fb.Video`, or an option is a
            string.
        ValueError: `order` is not a permutation or a known column, an `fb.Image` targets a column
            that is not an image or mask, a video column has no media index, or `out` is a URL.
        RuntimeError: `forebay-manifest` is not available.
    """
    out = location(out)
    import lance
    import pyarrow as pa
    from lance.blob import blob_array, blob_field

    from forebay import Pipeline
    from forebay.gop import Video, choose_gop, choose_per_video
    from forebay.kinds import Kind, kinds as kinds_of
    from forebay.tools.union import _objects_at, _read_manifest

    src_uri = src if isinstance(src, str) else src.uri
    endpoint = endpoint or getattr(src, "endpoint", None)
    rows_tbl, objs, meta = _read_manifest(src_uri, endpoint)
    objs = _objects_at(objs, meta["dataset_uri"], src_uri)
    n_src = rows_tbl.num_rows
    cols = list(columns or meta["blob_columns"])
    transcode = dict(transcode or {})
    for c, v in transcode.items():
        check_option(v, (Image, Video), f"bake(transcode={{{c!r}: ...}})")
    ks = kinds_of(src_uri)
    role = {c: (ks[c].role if c in ks else Role.IMAGE) for c in cols}
    for c, v in transcode.items():
        k = ks.get(c)
        if isinstance(v, Image) and (role.get(c, Role.IMAGE) not in (Role.IMAGE, Role.MASK)
                                     or (k is not None and k.codec in (Codec.RAW, Codec.NPY, Codec.UTF8, Codec.H264,
                                                                       Codec.HEVC))):
            raise ValueError(f"transcode {c}: fb.Image on a {k.codec if k else '?'} {role.get(c)!r} column "
                             "(images and masks only; fb.set_kinds if the kind is wrong)")
    perm = _plan_order(order, n_src) if isinstance(order, Pipeline) else _order(rows_tbl, order, n_src)
    if rows is not None:
        keep = set(int(r) for r in rows)
        perm = np.asarray([r for r in perm if int(r) in keep], np.int64)
    videos = {c: v for c, v in transcode.items() if isinstance(v, Video)}
    derived: dict[str, str] = {}  # index column -> its video column
    for c in videos:
        ic = f"{c}_index"
        if ic not in meta["blob_columns"]:
            raise ValueError(f"transcode {c}: a video column needs its media index column {ic}")
        derived[ic] = c
        if ic in cols:
            cols.remove(ic)
        cols.insert(cols.index(c) + 1, ic)
    gop_reports: dict[str, GopReport | PerVideoReport] = {}
    probes: dict[str, dict[tuple[float, int], str]] = {}
    pv_work: list[str] = []
    for c, v in list(videos.items()):
        if v.gop is Gop.PER_VIDEO:
            pipe = v.pipeline or (order if isinstance(order, Pipeline) else None)
            if pipe is None:
                raise ValueError(f"transcode {c}: fb.Video(gop=fb.Gop.PER_VIDEO) needs pipeline= (or order=pipe)")
            pv_work.append(tempfile.mkdtemp(prefix="forebay-pergop-", dir=tmpdir))
            pv_report, probes[c] = choose_per_video(pipe, v, src_uri, perm.tolist(), pv_work[-1], manifest_bin, endpoint,
                                                     column=c)
            gop_reports[c] = pv_report
            videos[c] = transcode[c] = replace(v, gop=pv_report.gops)
        elif v.gop is Gop.AUTO:
            pipe = v.pipeline or (order if isinstance(order, Pipeline) else None)
            if pipe is None:
                raise ValueError(f"transcode {c}: fb.Video(gop=fb.Gop.AUTO) needs pipeline= (or order=pipe)")
            gop_report = choose_gop(pipe, v, src=src_uri, tmpdir=tmpdir, manifest_bin=manifest_bin,
                                    endpoint=endpoint, rows=perm.tolist() if rows is not None else None, column=c)
            gop_reports[c] = gop_report
            videos[c] = transcode[c] = replace(v, gop=gop_report.chosen)
    n = len(perm)
    loc = {c: (np.asarray(rows_tbl.column(f"{c}.object")), np.asarray(rows_tbl.column(f"{c}.offset")),
               np.asarray(rows_tbl.column(f"{c}.len"))) for c in cols}
    # Unique blobs in first-use order (rows in the new order, a row's columns together).
    uid: dict[tuple[object, ...], int] = {}
    uid_row: dict[int, int] = {}  # video uid -> its first source row (per-video GOPs, probes)
    seq: list[tuple[str, int, int, int, int | None]] = []  # (column, object, offset, len, video uid for a derived index) per unique blob, in write order
    refs = {c: np.empty(n, np.int64) for c in cols}
    src_bytes = 0
    for new, r in enumerate(perm):
        for c in cols:
            o, off, ln = int(loc[c][0][r]), int(loc[c][1][r]), int(loc[c][2][r])
            src_bytes += ln
            key: tuple[object, ...]
            vu: int | None
            if c in derived:  # rebuilt from its video's new encode
                vu = int(refs[derived[c]][new])
                key = ("index of", vu)
            else:
                # Keyed by the transcode (not the column): a frame used as img2 and as the next
                # pair's img1 is one blob; a raw and a transcoded copy of the same bytes are two.
                key, vu = (repr(transcode.get(c)), o, off, ln), None
            if key not in uid:
                uid[key] = len(seq)
                if c in videos:
                    uid_row[len(seq)] = int(r)
                seq.append((c, o, off, ln, vu))
            refs[c][new] = uid[key]
    def vlabel(v: Video) -> str:
        g = (f"per-video GOP ({len(set(v.gop.values()))} values)" if isinstance(v.gop, dict)
             else "encoder GOP" if v.gop is None else f"gop {v.gop:g} s")
        return f"h264 {g} ({v.encoder.value})" + (f" short side {v.short_side}" if v.short_side else "")

    labels = {c: (v.label() if isinstance(v, Image) else vlabel(v)) for c, v in transcode.items()}
    rep = BakeReport(rows=n, columns=cols, unique_blobs=len(seq), blob_refs=n * len(cols), source_bytes=src_bytes,
                     unique_bytes=sum(s[3] for s in seq), out=out, gop=gop_reports or None, transcoded=labels)
    if dry_run:
        for d in pv_work:
            shutil.rmtree(d, ignore_errors=True)
        return rep
    remote = out.startswith("s3://")
    if out.startswith(("http://", "https://")):
        raise ValueError("bake: OUT is a local directory or s3:// prefix")
    blobs_uri = out.rstrip("/") + "/blobs.lance"
    so = _storage_options(out, endpoint)
    # Resumable: blobs are appended in commits of `commit_blobs`; after each, OUT/_forebay_bake/
    # progress.json records how far it got (and the stats the final scalars need). A rerun with the
    # same inputs continues after the last commit; other inputs start over.
    import hashlib
    import json

    fp = hashlib.sha1(json.dumps([src_uri, cols, labels, rows_per_file, len(seq),
                                  hashlib.sha1(repr(seq).encode()).hexdigest()]).encode()).hexdigest()
    prog = _Progress(out, endpoint)
    state = prog.load() if resume else None
    if not (state and state.get("fingerprint") == fp and state.get("done", 0) > 0):
        state = None
        if not remote:
            shutil.rmtree(blobs_uri, ignore_errors=True)
    if not remote:
        os.makedirs(out, exist_ok=True)
    uri_of = [_obj_uri(src_uri, o) for o in objs]
    sch = pa.schema([pa.field("id", pa.int64()), pa.field("column", pa.string()),
                     blob_field("data", dedicated_size_threshold=1 << 40)])
    written = [state["written"] if state else 0]
    new_index: dict[int, bytes] = {}  # video uid -> its rebuilt media index
    # transcoded uid -> {width, height (, fps, duration_s)} of the new encode
    stats: dict[int, JSON] = {int(k): v for k, v in state["stats"].items()} if state else {}
    done0 = state["done"] if state else 0
    work = tempfile.mkdtemp(prefix="forebay-bake-", dir=tmpdir)
    nw = workers or max([v.workers for v in transcode.values()] or [1])
    pool = cf.ThreadPoolExecutor(nw) if transcode else None

    def video(u: int, b: bytes, v: Video, c: str) -> tuple[bytes, bytes, dict[str, _IngestValue]]:
        import forebay._forebay as fbn
        from forebay.tools.ingest_lance import encode_video

        row = uid_row.get(u)
        gop = v.gop
        assert not isinstance(gop, Gop)  # (AUTO / PER_VIDEO were resolved to seconds above)
        g = gop[row] if isinstance(gop, dict) and row is not None else gop
        assert not isinstance(g, dict)
        probe = probes.get(c, {}).get((g, row)) if g is not None and row is not None else None
        if probe is not None:  # encoded at this GOP while choosing it
            ix, st = fbn.ingest(probe)
            with open(probe, "rb") as f:
                data = f.read()
            os.unlink(probe)
            return data, ix, st
        a, z = os.path.join(work, f"{u}.in"), os.path.join(work, f"{u}.mp4")
        with open(a, "wb") as f:
            f.write(b)
        try:
            encode_video(a, z, g, v.short_side, v.crf, v.preset, v.encoder)
            ix, st = fbn.ingest(z)
            with open(z, "rb") as f:
                return f.read(), ix, st
        finally:
            for p in (a, z):
                if os.path.exists(p):
                    os.unlink(p)

    def batches(lo: int, hi: int) -> Iterator["pa.RecordBatch"]:
        files: dict[int, IO[bytes]] = {}
        try:
            for s in range(lo, hi, 256):
                part = seq[s:min(s + 256, hi)]
                raw: list[bytes | None] = []
                for c, o, off, ln, vu in part:
                    if vu is not None:
                        raw.append(None)
                        continue
                    f = files.get(o)
                    if f is None:
                        f = files[o] = M.open_ranged(uri_of[o], endpoint)
                    f.seek(off)
                    raw.append(f.read(ln))
                jobs: dict[int, cf.Future[tuple[Any, ...]]] = {}
                for j, (c, o, off, ln, vu) in enumerate(part):
                    if c in transcode and vu is None and ln:
                        t = transcode[c]
                        rj = raw[j]
                        assert pool is not None and rj is not None
                        jobs[j] = (pool.submit(video, s + j, rj, t, c) if isinstance(t, Video)
                                   else pool.submit(_image_job, rj, t, role[c]))
                data: list[bytes] = []
                for j, (c, o, off, ln, vu) in enumerate(part):
                    if vu is not None:
                        b = new_index.pop(vu, b"")
                    elif j in jobs:
                        res = jobs[j].result()
                        keep = ("width", "height", "fps", "duration_s")
                        if c in videos:
                            b, new_index[s + j], st = res
                        else:
                            b, st = res
                        stats[s + j] = {k: st[k] for k in keep if k in st}
                    else:
                        rj = raw[j]
                        assert rj is not None
                        b = rj
                    written[0] += len(b)
                    data.append(b)
                yield pa.record_batch([pa.array(range(s, s + len(part)), pa.int64()),
                                       pa.array([p[0] for p in part]), blob_array(data)], schema=sch)
        finally:
            for f in files.values():
                f.close()

    try:
        s0, commits = done0, 0
        while s0 < len(seq):
            s1 = min(len(seq), s0 + max(1, commit_blobs))
            while s1 < len(seq) and seq[s1][4] is not None:  # a video and its rebuilt index together
                s1 += 1
            lance.write_dataset(pa.RecordBatchReader.from_batches(sch, batches(s0, s1)), blobs_uri, schema=sch,
                                mode="overwrite" if s0 == 0 else "append", max_rows_per_file=rows_per_file,
                                storage_options=so or None)
            s0 = s1
            prog.save({"fingerprint": fp, "done": s0, "written": written[0], "stats": stats})
            commits += 1
            if _fail_after_commits is not None and commits >= _fail_after_commits and s0 < len(seq):
                raise RuntimeError(f"bake stopped after {commits} commits (test hook)")
        exe = manifest_bin or shutil.which("forebay-manifest")
        if exe is None:
            raise RuntimeError("bake needs forebay-manifest (pass manifest_bin= or put it on PATH)")
        bman = os.path.join(work, "blobs")
        subprocess.run([exe, blobs_uri, "--out", os.path.join(bman, "_forebay"), "--blob", "data", "--column", "id",
                        *[x for k, v in so.items() for x in ("--storage-option", f"{k}={v}")]],
                       check=True, capture_output=True)
        brows, bobjs, bmeta = _read_manifest(bman)
    finally:
        if pool is not None:
            pool.shutdown()
        for d in pv_work:
            shutil.rmtree(d, ignore_errors=True)
    bobjs = _objects_at(bobjs, bmeta["dataset_uri"], blobs_uri)
    shutil.rmtree(work, ignore_errors=True)
    ids = np.asarray(brows.column("id"))
    pos = np.empty(len(ids), np.int64)
    pos[ids] = np.arange(len(ids))  # unique id -> manifest row
    bo, boff, bln = (np.asarray(brows.column(f"data.{k}")) for k in ("object", "offset", "len"))
    blobs = {c: (bo[pos[refs[c]]].tolist(), boff[pos[refs[c]]].tolist(), bln[pos[refs[c]]].tolist()) for c in cols}
    scal = [c for c in meta["scalar_columns"] if c in rows_tbl.column_names]
    scalars: dict[str, list[Any]] = {c: [rows_tbl.column(c)[int(r)].as_py() for r in perm] for c in scal}
    # Provenance: each baked row's row in the source (composed through a bake of a bake: the
    # source's own source_row is carried above), for side tables keyed by the original rows
    # (forebay.source_rows).
    scalars.setdefault("source_row", [int(r) for r in perm])
    geo = [c for c in transcode if c in cols]
    if len(geo) == 1 or videos:  # width / height (/ fps / duration) describe the one transcoded column
        gcol = next(iter(videos), geo[0] if geo else None)
        for sk in ("width", "height", "fps", "duration_s"):
            if sk in scalars and gcol is not None:
                scalars[sk] = [stats.get(int(u), {}).get(sk, x) for u, x in zip(refs[gcol], scalars[sk])]
    out_kinds: dict[str, Kind] = {c: ks[c] for c in cols if c in ks}
    for c, how in transcode.items():
        k = out_kinds.get(c, Kind(role=Role.IMAGE if isinstance(how, Image) else Role.NONE))
        if isinstance(how, Video):
            out_kinds[c] = Kind(Codec.H264, k.role)
        elif how.codec is Codec.RAW:
            assert how.geometry is not None  # (checked in Image.__post_init__)
            lane_out = _lane_output(np.zeros((1, 1, 3), np.uint8), how.geometry)
            out_kinds[c] = Kind(Codec.RAW, k.role, DType.UINT8, tuple(lane_out.shape))
        else:
            out_kinds[c] = Kind(how.codec, k.role, k.dtype, k.shape)
    out_uri = out if remote else os.path.abspath(out)
    M.write_manifest(out_uri, blobs, scalars, bobjs, "forebay.bake", None, endpoint, out_kinds)
    _carry_annotations(src, out_uri, rep)
    rep.out_bytes = written[0]
    prog.clear()
    rep.resumed_from = done0
    if verify:
        rep.verify = _verify(rows_tbl, uri_of, perm, out_uri, cols, transcode, derived, role, verify, endpoint)
    return rep


def _read(uri: str, off: int, ln: int, endpoint: str | None) -> bytes:
    with M.open_ranged(uri, endpoint) as f:
        f.seek(off)
        data: bytes = f.read(ln)
        return data


def _psnr(a: NDArray, b: NDArray) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(10 * np.log10(255.0 ** 2 / max(np.mean((a - b) ** 2), 1e-12)))


def _video_frames(data: bytes, k: int, size: tuple[int, int] | None = None) -> list[NDArray]:
    import cv2

    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    try:
        tmp.write(data)
        tmp.close()
        cap = cv2.VideoCapture(tmp.name)
        out: list[NDArray] = []
        while len(out) < k:
            ok, fr = cap.read()
            if not ok:
                break
            out.append(fr if size is None else cv2.resize(fr, size, interpolation=cv2.INTER_AREA))
        cap.release()
        return out
    finally:
        os.unlink(tmp.name)


def _verify(rows_tbl: "pa.Table", uri_of: Sequence[str], perm: I64, out_uri: str, cols: Sequence[str],
            transcode: "Mapping[str, Image | Video]", derived: Mapping[str, str], role: Mapping[str, Role], k: int,
            endpoint: str | None) -> dict[str, dict[str, int | str | bool | float]]:
    """Compare k sampled rows of the bake with the source, per column (see the module doc)."""
    from forebay import decode_blob
    from forebay.gop import Video
    from forebay.tools.union import _objects_at, _read_manifest

    brows, bobjs, bmeta = _read_manifest(out_uri, endpoint)
    bobjs = _objects_at(bobjs, bmeta["dataset_uri"], out_uri)
    b_uri = [_obj_uri(out_uri, o) for o in bobjs]
    pick = sorted(set(np.linspace(0, len(perm) - 1, min(k, len(perm))).round().astype(int).tolist()))
    res: dict[str, dict[str, int | str | bool | float]] = {}
    for c in cols:
        if c in derived:
            continue
        t = transcode.get(c)
        mode = ("bytes" if t is None else "psnr" if isinstance(t, Video) or not t.lossless else "pixels")
        ps: list[float] = []
        ok = True
        for new in pick:
            r = int(perm[new])
            sb = _read(uri_of[rows_tbl.column(f"{c}.object")[r].as_py()], rows_tbl.column(f"{c}.offset")[r].as_py(),
                       rows_tbl.column(f"{c}.len")[r].as_py(), endpoint)
            bb = _read(b_uri[brows.column(f"{c}.object")[new].as_py()], brows.column(f"{c}.offset")[new].as_py(),
                       brows.column(f"{c}.len")[new].as_py(), endpoint)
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
                want = _resized(_decode_image(sb, role[c]), t, role[c])
                if t.codec is Codec.RAW:
                    assert t.geometry is not None  # (checked in Image.__post_init__)
                    ok &= bb == _lane_output(want, t.geometry).tobytes()
                elif t.codec is Codec.FBZC:
                    got = np.frombuffer(decode_blob(bb), np.uint8)
                    ok &= got.size == want.size and bool(np.array_equal(got, want.reshape(-1)))
                else:
                    got = _decode_image(bb, role[c])
                    ok &= got.shape == want.shape
                    if got.shape == want.shape:
                        if t.lossless:
                            ok &= bool(np.array_equal(got, want))
                        else:
                            ps.append(_psnr(got, want))
        v: dict[str, int | str | bool | float] = {"rows": len(pick), "mode": mode, "ok": bool(ok)}
        if ps:
            psnr_min = float(np.min(ps))
            v.update(psnr_mean=float(np.mean(ps)), psnr_min=psnr_min)
            v["ok"] = bool(ok and psnr_min > 30.0)
        res[c] = v
    return res


class _Progress:
    """OUT/_forebay_bake/progress.json (local or s3://): an interrupted bake's state."""

    def __init__(self, out: str, endpoint: str | None) -> None:
        self.out, self.endpoint = out.rstrip("/"), endpoint
        self.path = self.out + "/_forebay_bake/progress.json"

    def _fs(self) -> "tuple[pafs.FileSystem | None, str]":
        scheme, store, key = M.split(self.path)
        if scheme == "file":
            return None, key
        return M._pa_fs(scheme, self.endpoint), f"{store}/{key}"

    def load(self) -> JSON | None:
        import json

        fs, path = self._fs()
        state: JSON
        try:
            if fs is None:
                with open(path) as f:
                    state = json.load(f)
                return state
            with fs.open_input_stream(path) as f:
                state = json.loads(f.read())
            return state
        except (OSError, ValueError):
            return None

    def save(self, state: Mapping[str, Any]) -> None:
        import json

        data = json.dumps(state).encode()
        fs, path = self._fs()
        if fs is None:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = path + ".tmp"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, path)  # atomic: a crash leaves the previous state
        else:
            with fs.open_output_stream(path) as f:
                f.write(data)

    def clear(self) -> None:
        fs, path = self._fs()
        try:
            if fs is None:
                shutil.rmtree(os.path.dirname(path), ignore_errors=True)
            else:
                fs.delete_dir(os.path.dirname(path))
        except OSError:
            pass


def _obj_uri(src_uri: str, obj: str) -> str:
    """A store-relative object name as a URI in the dataset's store."""
    scheme, store, _ = M.split(src_uri)
    if scheme == "file":
        return "/" + obj
    return f"{scheme}://{store}/{obj}"


def on_rows_of(pipe: "Pipeline", src: "Dataset") -> "Pipeline":
    """Return `pipe` reading dataset `src`, a bake of its source or a sample of one.

    The per-row inputs keyed by the source's rows (the plan's weights tuple, an image lane's
    `bucket_of` list) follow their rows (`forebay.source_rows`), so they stay attached to the same
    samples.

    Args:
        pipe: The pipeline over the original dataset.
        src: The bake (or sample) to read instead.
    """
    import forebay as fb

    p2 = replace(pipe, plan=replace(pipe.plan, source=src))
    rows = fb.source_rows(p2)
    n_src = len(fb.source_rows(pipe))

    def remap(v: Sequence[Any]) -> tuple[Any, ...]:
        return tuple(np.asarray(v)[rows].tolist()) if len(v) == n_src else tuple(v)

    w = pipe.plan.weights
    if isinstance(w, (tuple, list)) and len(w) and all(isinstance(x, (int, float, np.integer, np.floating)) for x in w[:8]):
        p2 = replace(p2, plan=replace(p2.plan, weights=remap(w)))
    ims: dict[str, Any] = {}
    for name in ("_image",):
        im = getattr(p2, name)
        if im is not None and isinstance(im.bucket_of, (list, tuple)):
            ims[name] = replace(im, bucket_of=list(remap(im.bucket_of)))
    more = tuple(replace(m, bucket_of=list(remap(m.bucket_of))) if isinstance(m.bucket_of, (list, tuple)) else m
                 for m in p2._more_images)
    return replace(p2, **ims, _more_images=more)


def _carry_annotations(src: "str | Dataset | Pack", out_uri: str, rep: BakeReport) -> None:
    """Carry the source's annotation sets beside the bake.

    They are keyed by the rows' `source` key (the bake keeps it), so they re-join on the baked rows
    in their new order (forebay.annotations)."""
    d = getattr(src, "uri", str(src))
    a = os.path.join(d, "_forebay", "annotations")
    if "://" in d or "://" in out_uri:
        if not d.startswith("file://") and os.path.isdir(a):
            rep.notes.append("annotation sets not carried (remote source / output): annotate the bake again")
        return
    if os.path.isdir(a):
        dst = os.path.join(out_uri, "_forebay", "annotations")
        shutil.copytree(a, dst, dirs_exist_ok=True)
        rep.notes.append(f"annotation sets carried: {', '.join(sorted(os.listdir(a)))} (re-joined by source key)")


def _lane_geometry(im: "_Image") -> Geometry | None:
    """Return the deterministic resize of image lane spec `im`, or None (random crops).

    The result is a Letterbox / ShortSide / Squash / Whole."""
    oh, ow = im.size
    cr = im.crop_resize   # (.image() stores an int crop_resize as a 1-tuple: the short side)
    if im.crop is Crop.NONE:
        return Letterbox((oh, ow), (oh, ow)) if im.letterbox else Whole((oh, ow))
    if im.crop is Crop.CENTER and cr is not None:
        if len(cr) == 1:
            return ShortSide(cr[0], (oh, ow))
        rh, rw = cr   # ((h, w): the resize before the centre crop)
        return Letterbox((rh, rw), (oh, ow)) if im.letterbox else Squash((rh, rw), (oh, ow))
    return None


def plan_bake(pipe: "Pipeline", codec: Codec | None = None,
              store: BakeStore = BakeStore.COMPACT) -> "tuple[dict[str, Image | Video], dict[str, LaneChange], list[str]]":
    """Plan what `fb.bake_for` would do for `pipe`.

    Deterministic image resizes (letterbox, squash, centre crops) are done by the bake, at exactly
    the lane's sizes. Random crops keep 1.43x headroom (short side 320 for 224 outputs). The image
    codec is FBZC (GPU-decodable with nvCOMP, exact) when nvCOMP is installed, else JPEG q95. Videos:
    the short side to the output (x1.43 with crop jitter), GOP measured for the clips (none forced
    for whole-video decode).

    Args:
        pipe: The pipeline to bake for.
        codec: Image codec: `fb.Codec.JPEG`, `FBZC` or `PNG`. `None`: FBZC if nvCOMP is installed,
            else JPEG.
        store: `fb.BakeStore.COMPACT` (FBZC / JPEG at the lane's sizes) or `fb.BakeStore.OUTPUT`
            (deterministic image lanes store their exact output tensors, raw `uint8 [3, H, W]`, read
            by the tensor lane at PCIe bandwidth with no decode; about 2.5x the bytes of compact
            FBZC).

    Returns:
        `(specs, lane, notes)`: column to its transcode spec, column to the image lane settings that
        change for the baked pipeline, and notes saying what was chosen and why.

    Raises:
        ValueError: `store=fb.BakeStore.OUTPUT` and an image lane has random crops.
        TypeError: `codec` or `store` is a string.
    """
    from forebay import _nvcomp_path
    from forebay.gop import Video

    store = BakeStore.of(store, "plan_bake(store=)")
    if codec is not None:
        codec = Codec.of_any(codec, "plan_bake(codec=)", (Codec.JPEG, Codec.FBZC, Codec.PNG))
    codec = codec or (Codec.FBZC if _nvcomp_path() is not None else Codec.JPEG)
    specs: dict[str, Image | Video] = {}
    lane: dict[str, LaneChange] = {}
    notes: list[str] = []
    for im in [x for x in (pipe._image, *pipe._more_images) if x is not None]:
        oh, ow = im.size
        g = _lane_geometry(im)
        side = max(256, 32 * round(1.43 * min(oh, ow) / 32))
        short_edge = None
        if im.crop is Crop.SHORT_EDGE and im.crop_resize is not None:
            # (detectron2 / YOLO resizes: the short side to one of the choices, the long side capped:
            # stored at the largest the lane can ask for, never more)
            short_edge = (int(max(im.crop_resize[:-2])), int(im.crop_resize[-2]))
        if store is BakeStore.OUTPUT:
            if g is None:
                raise ValueError(f"store=fb.BakeStore.OUTPUT: {im.column} has random crops (only deterministic lanes)")
            specs[im.column] = Image(Codec.RAW, geometry=g)
            lane[im.column] = {"tensor": (3, oh, ow)}
            notes.append(f"{im.column}: the lane's output, raw uint8 [3, {oh}, {ow}] (tensor lane)")
            continue
        spec: Image
        if short_edge is not None:
            spec = Image(codec, short_side=short_edge[0], max_side=short_edge[1], quality=95)
            why = " (short-edge resize: the largest short side and the long-side cap)"
        elif g:
            spec, why = Image(codec, geometry=g, quality=95), ""
        else:
            spec = Image(codec, short_side=side, quality=95)
            why = f" (random crops: short side {side})"
        specs[im.column] = spec
        lane[im.column] = {"format": ImageFormat.FBZC} if codec is Codec.FBZC else {}
        notes.append(f"{im.column}: {spec.label()}{why}")
    for vd in ((pipe._video,) if pipe._video is not None else ()) + pipe._more_videos:
        h, w = vd.size
        jitter = vd.crop is not None or any(vd.crop_jitter)
        side = int(max(h, w) * (1.43 if jitter else 1.0))
        side += side % 2
        whole = vd.whole
        specs[vd.column] = Video(gop=None if whole else Gop.AUTO, short_side=side, pipeline=pipe)
        notes.append(f"{vd.column}: H.264, short side {side}"
                     + (", encoder GOP (whole videos)" if whole else ", GOP measured"))
    return specs, lane, notes


def choose_frames(pipe: "Pipeline", specs: "Mapping[str, Image | Video]", candidates: Sequence[int] = (2, 4, 8, 16),
                  sample: int = 1600, budget: float = 1.03, tmpdir: str | None = None,
                  manifest_bin: str | None = None) -> tuple[int, list[tuple[int, float, int]]]:
    """Choose the FBZC frame size for the GPU-decoded image columns, measured.

    `sample` rows are baked at each candidate frame size and `pipe` is run on each. nvCOMP
    parallelises over frames: too large starves the GPU, too small adds per-frame cost; the best
    depends on the GPU and the image size. Every column the pipeline reads is baked, FBZC ones at
    each candidate. The choice is the fastest within `budget` x the smallest bytes.

    Args:
        pipe: The pipeline to run on each bake.
        specs: `plan_bake`'s transcodes.
        candidates: Frame sizes to try, in KiB.
        sample: Dataset rows baked per candidate.
        budget: Bytes allowed, as a multiple of the smallest candidate's.
        tmpdir: Scratch directory (default: the system temp directory).
        manifest_bin: Path of `forebay-manifest` (default: found on `PATH`).

    Returns:
        `(KiB, [(KiB, images/s, bytes)])`: the chosen frame size and the measurements.
    """
    import tempfile

    from forebay.tuning import measure

    n = _dataset_rows(pipe)  # dataset rows (epoch_samples counts uses)
    rows = sorted(set(np.linspace(0, n - 1, min(sample, n)).round().astype(int).tolist()))
    work = tempfile.mkdtemp(prefix="forebay-frames-", dir=tmpdir)
    table: list[tuple[int, float, int]] = []
    try:
        for kb in candidates:
            out = os.path.join(work, f"f{kb}")
            # Every column the pipeline reads (pairs, stereo, multi-camera: all FBZC columns at kb).
            tr = {c: (replace(sp, chunk_kb=kb) if isinstance(sp, Image) and sp.codec is Codec.FBZC else sp)
                  for c, sp in specs.items()}
            r = bake(pipe.plan.source, out, rows=rows, transcode=tr, manifest_bin=manifest_bin, tmpdir=tmpdir)
            p = baked_pipeline(pipe, out, Codec.FBZC)
            steps = max(4, len(rows) // pipe.plan.local_batch)
            rate = max(measure(p, None, batches=max(2, steps - 4), warmup=min(4, steps // 2))[0] for _ in range(2))
            table.append((kb, rate, r.out_bytes))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    small = min(t[2] for t in table)
    ok = [t for t in table if t[2] <= budget * small] or table
    return max(ok, key=lambda t: t[1])[0], table


def _dataset_rows(pipe: "Pipeline") -> int:
    """The source dataset's row count (epoch_samples counts uses)."""
    return int(pipe.attributes().rows)


def _page_cache_bytes() -> int | None:
    from forebay.host import available_ram_bytes

    return available_ram_bytes() or None


def choose_codec(pipe: "Pipeline", candidates: Sequence[Codec] = (Codec.JPEG, Codec.FBZC), sample: int = 4096,
                 batches: int = 30, tmpdir: str | None = None,
                 manifest_bin: str | None = None) -> tuple[Codec, list[tuple[Codec, float, float]]]:
    """Choose the image codec for `bake_for`, measured on this machine.

    `sample` rows are baked in each candidate and `pipe` is run on each. GPU FBZC decompression vs
    CPU / GPU JPEG decode: which is faster depends on the GPU, the cores and the image sizes. On an
    8 GB RTX 2060 SUPER with 12 cores, ImageNet random crops ran 11.9k/s from JPEG and 6.3k/s from
    FBZC. The choice is the fastest; the smaller one within 3%.

    Args:
        pipe: The pipeline to run on each bake.
        candidates: Codecs to try.
        sample: Dataset rows baked per candidate.
        batches: Batches measured per candidate.
        tmpdir: Scratch directory (default: the system temp directory).
        manifest_bin: Path of `forebay-manifest` (default: found on `PATH`).

    Returns:
        `(codec, [(codec, images/s, bytes per row)])`: the chosen codec and the measurements.
    """
    import tempfile

    from forebay.tuning import measure

    n = _dataset_rows(pipe)  # dataset rows (epoch_samples counts uses)
    rows = sorted(set(np.linspace(0, n - 1, min(sample, n)).round().astype(int).tolist()))
    work = tempfile.mkdtemp(prefix="forebay-codec-", dir=tmpdir)
    table: list[tuple[Codec, float, float]] = []
    try:
        for codec in candidates:
            specs, _, _ = plan_bake(pipe, codec)
            out = os.path.join(work, codec.value)
            r = bake(pipe.plan.source, out, rows=rows, transcode=specs, manifest_bin=manifest_bin, tmpdir=tmpdir)
            p = baked_pipeline(pipe, out, codec)
            rate = max(measure(p, None, batches=batches, warmup=5, min_seconds=2.0)[0] for _ in range(2))
            table.append((codec, rate, r.out_bytes / len(rows)))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    best = max(t[1] for t in table)
    ok = [t for t in table if t[1] >= best / 1.03]
    return min(ok, key=lambda t: t[2])[0], table


def bake_for(pipe: "Pipeline", out: str, codec: Codec | None = None, verify: int = 16, frames: int | None = None,
             store: BakeStore = BakeStore.COMPACT, **kw: Unpack[BakeKwargs]) -> BakeReport:
    """Bake `pipe`'s dataset for `pipe`.

    Uses `plan_bake`'s transcodes and writes the rows in the pipeline's read order into `out`.
    `report.pipeline` is `pipe` reading the bake (images decoded as FBZC on the GPU when baked so).

    ```python
    report = fb.bake_for(pipe, "imnet-baked/")
    fast = report.pipeline
    ```

    Args:
        pipe: The pipeline to bake for.
        out: Output directory or `s3://` prefix.
        codec: Image codec. `None`: FBZC when the source is lossless; otherwise measured
            (`choose_codec`) when both JPEG and FBZC are possible here.
        verify: Rows decoded from the source and the bake and compared (see `fb.bake`). 0: skip.
        frames: FBZC frame size in KiB, or `None` to measure it on this GPU (`choose_frames`).
        store: `fb.BakeStore.COMPACT` (FBZC / JPEG at the lane's sizes) or `fb.BakeStore.OUTPUT`
            (the lane's exact output tensors; see `plan_bake`).
        **kw: `fb.bake`'s `columns`, `rows_per_file`, `dry_run`, `endpoint`, `manifest_bin`, `rows`,
            `tmpdir`, `workers`, `resume`, `commit_blobs`. `tmpdir` defaults to `.forebay-tmp` beside a
            local `out`.

    Returns:
        A `BakeReport` whose `pipeline` reads the bake and whose `notes` say what was chosen.

    Raises:
        TypeError: `codec` or `store` is a string, or `frames` is not an int or `None`.
    """
    out = location(out)
    import forebay as fb
    from forebay import _nvcomp_path

    store = BakeStore.of(store, "bake_for(store=)")
    if codec is not None:
        codec = Codec.of_any(codec, "bake_for(codec=)", (Codec.JPEG, Codec.FBZC, Codec.PNG))
    if frames is not None and not isinstance(frames, int):
        raise TypeError(f"bake_for(frames=): KiB (an int) or None (measured) (got {frames!r})")
    if kw.get("tmpdir") is None and "://" not in out:
        # Sample bakes and manifests next to the output, not the system temp (often RAM: tmpfs).
        kw["tmpdir"] = os.path.join(os.path.dirname(os.path.abspath(out)), ".forebay-tmp")
        os.makedirs(kw["tmpdir"], exist_ok=True)
    pre: list[str] = []
    has_images = any(x is not None for x in (pipe._image, *pipe._more_images))
    # JPEG is a candidate only when every image column already is lossy (JPEG / AVIF / WebP); a
    # lossless source (PNG flow / depth frames) must stay exact: FBZC.
    lossy_ok = False
    if has_images:
        from forebay.kinds import kinds

        src = pipe.plan.source
        ks = kinds(getattr(src, "uri", src))
        cols = [x.column for x in (pipe._image, *pipe._more_images) if x is not None]
        lossy_ok = all(c in ks and ks[c].codec in (Codec.JPEG, Codec.AVIF, Codec.WEBP) for c in cols)  # lossy sources
    if codec is None and store is BakeStore.COMPACT and has_images and _nvcomp_path() is not None and not lossy_ok:
        codec = Codec.FBZC
        pre.append("image codec: FBZC (the source is lossless; JPEG would change pixels)")
    if codec is None and store is BakeStore.COMPACT and has_images and _nvcomp_path() is not None:
        codec, table = choose_codec(pipe, tmpdir=kw.get("tmpdir"), manifest_bin=kw.get("manifest_bin"))
        n = _dataset_rows(pipe)  # dataset rows (epoch_samples counts uses)
        cache = _page_cache_bytes()
        pre.append("image codec measured: " + ", ".join(
            f"{c} {r:.0f}/s {b / 1e3:.0f} KB/row (~{b * n / 1e9:.1f} GB"
            + (f", {'fits' if b * n < 0.8 * cache else 'exceeds'} page cache {cache / 1e9:.0f} GB" if cache else "")
            + ")" for c, r, b in table) + f" -> {codec}")
    specs, lane, notes = plan_bake(pipe, codec, store)
    notes = pre + notes
    fz = [c for c, sp in specs.items() if isinstance(sp, Image) and sp.codec is Codec.FBZC]
    if fz:
        if frames is None:
            kb, frame_table = choose_frames(pipe, specs, tmpdir=kw.get("tmpdir"), manifest_bin=kw.get("manifest_bin"))
            notes.append(f"{', '.join(fz)}: FBZC frames {kb} KiB, measured: " + ", ".join(
                f"{k} KiB {r:.0f}/s {b / 1e6:.0f} MB" for k, r, b in frame_table))
        else:
            kb = int(frames)
        for c in fz:
            sp = specs[c]
            assert isinstance(sp, Image)
            specs[c] = replace(sp, chunk_kb=kb)
    rep = bake(pipe.plan.source, out, order=pipe, transcode=specs, verify=verify, **kw)
    rep.pipeline = baked_pipeline(pipe, out, codec, endpoint=kw.get("endpoint"), store=store)
    if rep.pipeline._bake_plan is not None:
        notes.append(describe_bake_plan(rep.pipeline._bake_plan))
    rep.notes = notes
    return rep


MIN_DIVERSITY = 0.97
"""Label diversity (distinct labels per batch vs i.i.d. sampling) a block plan for a bake must keep."""


def _mem_available_mb() -> int:
    from forebay.host import available_ram_bytes

    return available_ram_bytes() // (1 << 20) or 8192


def block_plan(pipe: "Pipeline", min_diversity: float = MIN_DIVERSITY) -> "tuple[Window, TradeoffRow] | None":  # (the Window, its Tradeoffs row)
    """Choose a window plan that reads `pipe`'s (baked) dataset in whole blocks, or keep its plan.

    A bake is laid out for the pipeline, so reading it item by item wastes it: one request per item
    (0.95-1.0 GETs per image measured on the zoo's bakes) where whole blocks need 0.01-0.17.
    `reuse=1` keeps every sample exactly once per epoch; what changes is the order (blocks in a
    fresh random order each epoch, items shuffled within a resident pool), so batches mix fewer
    distant rows. The candidates are compared with `Pipeline.tradeoffs` (no IO): the fewest GETs per
    sample whose label diversity stays at least `min_diversity` of i.i.d.; datasets without labels
    get the smallest pool that holds at least 8 blocks (there are no labels to judge mixing by, and
    the arena, four pools, is resident: CLIP's 1 GB pool held ~5 GB; bakes are laid out shuffled, so
    small pools still mix). Pools are sized to the available memory, and blocks must at least halve
    the requests.

    Args:
        pipe: The pipeline reading the bake.
        min_diversity: Label diversity, as a share of i.i.d. sampling, the plan must keep.

    Returns:
        `(Window, row)`: the window and its row of the `Tradeoffs` comparison; or `None` when the
        pipeline already has a window plan or a rule, is video / patches / audio / python, or no
        block plan qualifies.
    """
    import forebay as fb
    from forebay.tradeoffs import tradeoffs

    if pipe.plan.window is not None or pipe.plan.rule is not None:
        return None
    if any(getattr(pipe, a, None) is not None for a in ("_video", "_patches", "_audio", "_python")):
        return None
    # The window arena holds four pools (the previous window, this one, two prefetched): pools whose
    # arena would take more than a quarter of the available memory are not candidates (RAFT's bake
    # with a 1 GB pool held ~4 GB of host memory and, with its page cache, hit a 12 GB limit).
    avail_mb = _mem_available_mb()
    pools = [pool for pool in (32, 64, 128, 256, 512, 1024) if 4 * pool <= max(avail_mb // 4, 256)]
    cands = [{"window": fb.Window(reuse=1, pool_mb=pool, block_mb=block)} for pool in pools for block in (2, 8, 16)]
    rows = tradeoffs(pipe, cands, steps=200, print_report=False)
    # Blocks must at least halve the requests (items read one GET each): samples of several MB
    # (RAFT: 0.89 GETs per sample in 8 MB blocks) gain nothing for the arena's memory.
    ok = [r for r in rows if (r["diversity"] is None or r["diversity"] >= min_diversity) and r["gets_per_sample"] <= 0.5]
    if not ok:
        return None
    if all(r["diversity"] is None for r in ok):  # no labels to judge mixing: the least memory, then fewest GETs
        w8 = [r for r in ok if r["overrides"]["window"].pool_mb >= 8 * r["overrides"]["window"].block_mb] or ok
        best = min(w8, key=lambda r: (r["overrides"]["window"].pool_mb, r["gets_per_sample"]))
    else:
        best = min(ok, key=lambda r: (r["gets_per_sample"], -(r["diversity"] or 0)))
    return best["overrides"]["window"], best


def describe_bake_plan(bp: "tuple[Window | None, TradeoffRow, Mapping[str, float]]") -> str:
    """Describe `baked_pipeline`'s read-plan choice in one line (`bake_for` notes).

    Args:
        bp: The choice, as stored in the baked pipeline's `_bake_plan`: the `Window` (or `None` for
            item reads), its `Tradeoffs` row, and the measured samples/s per plan (empty if not
            measured).
    """
    w, row, rates = bp
    div = "n/a (no labels)" if row["diversity"] is None else f"{row['diversity']:.3f} of i.i.d."
    meas = (" measured here: items " + f"{rates['items']:.0f}/s, blocks {rates['blocks']:.0f}/s;") if rates else ""
    if w is None:
        return (f"reads: item by item (~1 GET per sample) kept:{meas} blocks would need "
                f"{row['gets_per_sample']:.3f} GETs per sample (label diversity {div}): use reads=fb.Reads.BLOCKS "
                "on object storage")
    return (f"reads: block plan Window(reuse=1, pool_mb={w.pool_mb}, block_mb={w.block_mb}):{meas} "
            f"{row['gets_per_sample']:.3f} GETs per sample, label diversity {div} (the order changes; each "
            "sample still once per epoch)")


def baked_pipeline(pipe: "Pipeline", out: str, codec: Codec | None = None, endpoint: str | None = None,
                   store: BakeStore | None = None, reads: Reads = Reads.AUTO) -> "Pipeline":
    """Return `pipe` reading a `bake_for(pipe, out)` bake, with its lanes switched as `plan_bake` says.

    The read-plan choice is the returned pipeline's `_bake_plan`: `(Window or None, its tradeoffs
    row, {plan: samples/s} when measured)`.

    Args:
        pipe: The pipeline the bake was made for.
        out: The bake.
        codec: The bake's image codec (`None`: read from the bake's kinds).
        endpoint: Object-store endpoint of `out`.
        store: `fb.BakeStore` of the bake (`None`: from the bake's kinds; raw image columns are
            output bakes).
        reads: `fb.Reads.BLOCKS` reads the bake in whole blocks (`block_plan`: a window plan, reuse
            1) when `pipe` has no window plan of its own; `ITEMS` reads item by item; `AUTO` uses
            blocks on object storage, where requests dominate, and locally whichever of the two
            measures faster here (about 2 x 40 batches: from the page cache item reads cost little
            and the window path's overhead can lose; CLIP's bake read 13.0k/s per item, 11.3k in
            blocks).

    Returns:
        The pipeline over the bake.

    Raises:
        TypeError: `reads`, `store` or `codec` is a string.
    """
    import forebay as fb
    from forebay.kinds import kinds

    reads = Reads.of(reads, "baked_pipeline(reads=)")
    if store is not None:
        store = BakeStore.of(store, "baked_pipeline(store=)")
    if codec is not None:
        codec = Codec.of_any(codec, "baked_pipeline(codec=)", (Codec.JPEG, Codec.FBZC, Codec.PNG))
    ks = kinds(out)
    if store is None:
        store = (BakeStore.OUTPUT if any(k.codec is Codec.RAW and k.role is Role.IMAGE for k in ks.values())
                 else BakeStore.COMPACT)
    if codec is None:
        # The bake's own image codec (bake_for measures it: JPEG or FBZC), not plan_bake's default:
        # opening a JPEG bake as FBZC failed every item.
        cols = [x.column for x in (pipe._image, *pipe._more_images) if x is not None]
        got = {ks[c].codec for c in cols if c in ks and ks[c].codec in (Codec.JPEG, Codec.FBZC)}
        if len(got) == 1:
            codec = got.pop()
    _, lane, _ = plan_bake(pipe, codec, store)
    src = fb.Dataset(out, endpoint=endpoint) if endpoint else fb.Dataset(out)
    p2 = on_rows_of(pipe, src)
    if store is BakeStore.OUTPUT:
        ims = [x for x in (p2._image, *p2._more_images) if x is not None]
        tensors = tuple((m.column, DType.UINT8, list(lane[m.column]["tensor"]), False) for m in ims)
        fields = p2._fields + (("label",) if "label" not in p2._fields and _has_label(src) else ())
        return replace(p2, _image=None, _more_images=(), _tensors=p2._tensors + tensors, _fields=fields)
    if p2._image is not None and p2._image.column in lane:
        p2 = replace(p2, _image=replace(p2._image, **lane[p2._image.column]))
    p2 = replace(p2, _more_images=tuple(replace(m, **lane.get(m.column, {})) for m in p2._more_images))
    # (Shuffle.NONE: storage order is the point, and a block plan reorders it; its reads are sequential anyway)
    if reads is not Reads.ITEMS and p2.plan.shuffle is not Shuffle.NONE:
        bp = block_plan(p2)
        if bp is not None:
            blocked = replace(p2, plan=replace(p2.plan, window=bp[0]))
            remote = "://" in out and not out.startswith("file://")
            if reads is Reads.AUTO and not remote:
                from forebay.tuning import measure

                rates = {"items": measure(p2, p2._tuning, 40, 8, 2.0)[0],
                         "blocks": measure(blocked, blocked._tuning, 40, 8, 2.0)[0]}
                if rates["items"] >= rates["blocks"]:
                    return replace(p2, _bake_plan=(None, bp[1], rates))
                return replace(blocked, _bake_plan=(bp[0], bp[1], rates))
            p2 = replace(blocked, _bake_plan=(bp[0], bp[1], {}))
    return p2


def _has_label(ds: "Dataset") -> bool:
    from forebay import attributes

    try:
        return "label" in attributes(ds)
    except Exception:  # noqa: BLE001
        return False
