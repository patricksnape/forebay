"""Write a dataset from values: blob columns into Arrow media files, everything else into the manifest.

This is the format `forebay.prime` writes, for data that is not in files yet: decoded frames, encoded tensors,
videos re-encoded on ingest. Rows go in the order they are written, `group_rows` per record batch, so a
group's values of one column are one contiguous range.

```python
from forebay import writer

schema = {"image": writer.Blob(), "label": np.int64, "caption": str, "boxes": writer.List(np.float32)}
with writer.Writer("data/ds", schema) as w:
    w.write({"image": jpegs, "label": labels, "caption": captions, "boxes": boxes})
ds = forebay.Dataset("data/ds")
```
"""
from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike

from forebay import _forebay, _table
from forebay._paths import location
from forebay.options import BlobFilter, Codec, DType, Role
from forebay.tools import _manifest as M

if TYPE_CHECKING:
    from forebay.kinds import Kind
    from forebay.priming import Geometry


@dataclass(frozen=True)
class Blob:
    """A column of binary payloads (images, video, tensors), stored in the media files and read by byte range."""


@dataclass(frozen=True)
class List:
    """A column of lists of numbers of `dtype` (e.g. keyframe times, boxes).

    Args:
        dtype: The element type."""

    dtype: Any


@dataclass(frozen=True)
class Tensor:
    """A column of arrays of `dtype` and `shape`, stored as raw bytes or compressed (read with `Pipeline.tensor`).

    A value is cast to `dtype` when NumPy casts it safely or within its kind (float64 to float32), else refused.

    Args:
        dtype: The element type ([`forebay.DType`][forebay.DType] or a NumPy dtype).
        shape: Each array's shape; `None` for a dimension that varies between rows (a ragged tensor).
        codec: `forebay.Codec.RAW` stores the array's bytes. `forebay.Codec.FBZC` stores them as a chunked,
            lossless zstd blob ([`encode_blob`][forebay.writer.encode_blob], with the byte-shuffle filter for
            dtypes of more than one byte); the tensor lane decodes it on its CPU threads. Compression helps
            when the data is compressible or the storage is remote.

    Raises:
        TypeError: `codec` is not a `forebay.Codec`.
        ValueError: `codec` is neither `RAW` nor `FBZC`.
    """

    dtype: Any
    shape: tuple[int | None, ...] = ()
    codec: Codec = Codec.RAW

    def __post_init__(self) -> None:
        """Check the codec."""
        object.__setattr__(self, "codec", Codec.of_any(self.codec, "Tensor(codec=)", (Codec.RAW, Codec.FBZC)))


@dataclass(frozen=True)
class Image:
    """A column of encoded images: how `Writer` encodes pixel arrays and how `forebay.prime` re-encodes an image column.

    A `Writer` value is an array `(height, width)` or `(height, width, channels)` of uint8 or uint16 (read with
    `Pipeline.image`). `forebay.prime` takes the column's encoded images. Each image is scaled so that its short
    side is at most `short_side` and its long side at most `max_side`, then encoded with `codec`. Images are
    never scaled up. Images are scaled with area interpolation and masks with nearest neighbour.

    ```python
    forebay.writer.Image()                                            # lossless PNG
    forebay.writer.Image(forebay.Codec.JPEG, short_side=320, quality=90)
    forebay.writer.Image(forebay.Codec.FBZC)                          # lossless, decodable on the GPU
    ```

    Args:
        codec: `forebay.Codec.PNG` is lossless (a `Writer` takes 1 to 4 channels, 8 or 16 bits). `JPEG` is lossy
            (8-bit RGB). `FBZC` is lossless, decodable on the GPU, and takes 8-bit RGB. Masks support only `PNG`.
            `RAW` stores a deterministic lane's output tensor and needs `geometry`, which `prime_for` sets.
        quality: The JPEG quality.
        chunk_kb: For FBZC, the size of each independent zstd frame, in KiB. Smaller frames give a GPU
            decompressor (nvCOMP) more parallel work per image; larger frames compress slightly better.
        short_side: The largest short side, in pixels. `None` sets no limit.
        max_side: The largest long side, in pixels. `None` sets no limit.
        geometry: A deterministic image lane's resize, done here instead of at load time: `forebay.priming.Letterbox`,
            `ShortSide`, `Squash` or `Whole`. `forebay.priming.prime_for` sets it. Each image is stored at the size
            the lane would resize it to, with dimensions of the same parity as the output so that the lane's
            centring offsets are whole pixels, and the lane then copies pixels one to one.

    Raises:
        TypeError: `codec` is not a `forebay.Codec`, for example a string, or `geometry` is not one of the four
            geometries.
        ValueError: `codec` is `RAW` without `geometry`.
    """

    codec: Codec = Codec.PNG
    quality: int = 90
    chunk_kb: int = 8
    short_side: int | None = None
    max_side: int | None = None
    geometry: Geometry | None = None

    def __post_init__(self) -> None:
        from forebay.priming import GEOMETRIES

        object.__setattr__(self, "codec", Codec.of_any(self.codec, "forebay.writer.Image(codec=)",
                                                       (Codec.JPEG, Codec.PNG, Codec.FBZC, Codec.RAW)))
        if self.geometry is not None and not isinstance(self.geometry, GEOMETRIES):
            raise TypeError("forebay.writer.Image(geometry=): forebay.priming Letterbox, ShortSide, Squash or Whole "
                            f"(got {self.geometry!r})")
        if self.codec is Codec.RAW and not self.geometry:
            raise ValueError("forebay.writer.Image(forebay.Codec.RAW) stores a deterministic lane's output: needs "
                             "geometry (forebay.priming.prime_for sets it)")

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


@dataclass(frozen=True)
class Volume:
    """A 3D image volume for [`Pipeline.patches`][forebay.Pipeline.patches]: an array `([C,] D, H, W)`.

    A dataset of volumes holds two, `image` and `label` (the label map, `label=True`, integers 0 to 255), stored in
    chunks of `chunk` voxels per side (FBZC each, so a patch reads only the chunks it touches) with an index of every
    label's voxels for drawing patch centres. [`forebay.index.from_loader`][forebay.index.from_loader] writes them
    (`forebay.tools.ingest_volumes` from files).

    Args:
        label: This column is the label map.
        chunk: Voxels per chunk side.
        level: The zstd level.
    """

    label: bool = False
    chunk: int = 32
    level: int = 3


@dataclass(frozen=True)
class Tokens:
    """A document's token ids, an array `(n,)`, for [`Pipeline.tokens`][forebay.Pipeline.tokens].

    [`forebay.index.from_loader`][forebay.index.from_loader] writes a loader's documents as Megatron shards, in order,
    and indexes them (`forebay.index.tokens`).

    Args:
        dtype: The stored ids: `forebay.DType.UINT16` (ids below 65,536) or `INT32`.
    """

    dtype: DType = DType.UINT16

    def __post_init__(self) -> None:
        if self.dtype not in (DType.UINT16, DType.INT32):
            raise ValueError("writer.Tokens(dtype=): forebay.DType.UINT16 or INT32 (Megatron's)")


@dataclass(frozen=True)
class LossMask:
    """A document's loss mask, beside a [`Tokens`][forebay.writer.Tokens] column.

    One value per id: 0 where the id does not count in the loss (`Pipeline.tokens(loss_mask=True)` reads it)."""


ColumnType = Any
"""A NumPy dtype, `str`, `List(dtype)`, `Blob()`, `Tensor(dtype, shape)`, `Image()`, or (for
`forebay.index.from_loader`) `Volume()`, `Tokens()` and `LossMask()`."""

#: Column types with layouts of their own (`forebay.index.from_loader` writes them, not `Writer`).
_LAYOUT_TYPES = (Volume, Tokens, LossMask)

#: The column types stored in the media files.
_BLOB_TYPES = (Blob, Tensor, Image)


def _array(name: str, v: Any) -> np.ndarray:
    """A value as a NumPy array (torch tensors are detached and moved to the host)."""
    if hasattr(v, "detach") and hasattr(v, "cpu"):
        v = v.detach().cpu().numpy()
    return np.asarray(v)


def _tensor_bytes(name: str, t: Tensor, v: Any) -> bytes:
    a = _array(name, v)
    dt = np.dtype(t.dtype.value if isinstance(t.dtype, DType) else t.dtype)
    if not np.can_cast(a.dtype, dt, casting="same_kind"):
        raise ValueError(f"writer: column {name!r} takes {dt} (Tensor), not {a.dtype}")
    if a.ndim != len(t.shape) or any(s is not None and s != d for s, d in zip(t.shape, a.shape)):
        raise ValueError(f"writer: column {name!r} takes arrays of shape {t.shape} (Tensor; None varies), not "
                         f"{a.shape}")
    a = np.ascontiguousarray(a, dt)
    if t.codec is Codec.FBZC:
        return encode_blob(a, BlobFilter.SHUFFLE if dt.itemsize > 1 else BlobFilter.NONE)
    return a.tobytes()


def _image_bytes(name: str, t: Image, v: Any) -> bytes:
    from forebay import _forebay

    a = _array(name, v)
    if a.ndim == 2:
        a = a[:, :, None]
    if a.ndim != 3 or a.shape[2] not in (1, 2, 3, 4) or a.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"writer: column {name!r} takes images (height, width[, channels <= 4]) of uint8 or uint16 "
                         f"(Image), not {a.dtype} {a.shape}: a CHW tensor needs .permute(1, 2, 0)")
    h, w, c = a.shape
    plain = t.short_side is None and t.max_side is None and t.geometry is None
    if t.codec is Codec.JPEG and (a.dtype != np.uint8 or c != 3):
        raise ValueError(f"writer: column {name!r} takes 8-bit RGB for JPEG (Image), not {a.dtype} {a.shape}")
    if t.codec is Codec.FBZC and (a.dtype != np.uint8 or c != 3):
        raise ValueError(f"writer: column {name!r} takes 8-bit RGB for FBZC (Image), not {a.dtype} {a.shape}")
    direct = t.codec in (Codec.PNG, Codec.JPEG) and plain
    png = bytes(_forebay.encode_image(np.ascontiguousarray(a).tobytes(), h, w, c, a.dtype.itemsize * 8,
                                      jpeg=direct and t.codec is Codec.JPEG, quality=int(t.quality)))
    if direct:
        return png
    # (FBZC, RAW and resizes go through the transcoder `forebay.prime` uses, from a lossless PNG)
    from forebay.priming import _image_job

    return _image_job(png, t, Role.IMAGE)[0]


def _blob_value(name: str, t: Any, v: Any) -> bytes:
    """A blob column's value as bytes: a Tensor's raw bytes, an Image encoded, a Blob as it is."""
    if v is None:
        return b""
    if isinstance(t, Tensor):
        return _tensor_bytes(name, t, v)
    if isinstance(t, Image):
        return _image_bytes(name, t, v)
    return bytes(v)


def _kind_of(t: Any) -> "Kind | None":
    """How a lane decodes a Tensor or Image column."""
    from forebay.kinds import Kind

    if isinstance(t, Tensor):
        dt = t.dtype if isinstance(t.dtype, DType) else DType(np.dtype(t.dtype).name)
        dims = [int(s) for s in t.shape if s is not None]
        fixed = tuple(dims) if len(dims) == len(t.shape) else None
        return Kind(t.codec, dtype=dt, shape=fixed)
    if isinstance(t, Image):
        if t.codec is Codec.RAW:
            assert t.geometry is not None  # (checked in Image.__post_init__)
            return Kind(Codec.RAW, Role.IMAGE, DType.UINT8, (3, *t.geometry.out))
        return Kind(t.codec, Role.IMAGE)
    return None


class Writer:
    """Write batches of rows to a dataset. Call `finish()` to publish its manifest, or use the writer as a context manager.

    Args:
        out: The dataset's directory or `s3://` prefix.
        schema: Column name to its type: `Blob()`, `List(dtype)`, a NumPy dtype or `str`. A number column with
            missing values (None) is stored as float64 with NaN.
        endpoint: The object-store endpoint for an `s3://` output.
        group_rows: Rows per record batch of the media files.
        file_mb: Target media file size in MiB. Forebay finishes the current row group before starting a new file.
        overwrite: Replace a dataset already at `out` (else that is an error).
        builder: Recorded in the manifest as the tool that wrote it.
        kinds: Blob column to its `forebay.kinds.Kind` (how lanes decode it), recorded in the manifest.

    Raises:
        FileExistsError: `out` holds a dataset and `overwrite` is false.
    """

    def __init__(self, out: str, schema: Mapping[str, ColumnType], endpoint: str | None = None,
                 group_rows: int = 64, file_mb: int = 1024, overwrite: bool = False,
                 builder: str = "forebay.writer", kinds: Mapping[str, Kind] | None = None) -> None:
        own = [c for c, t in schema.items() if isinstance(t, _LAYOUT_TYPES)]
        if own:
            raise ValueError(f"Writer: {own} are volume or token columns, written in layouts of their own: use "
                             "forebay.index.from_loader")
        out = location(out)
        self.out = out if "://" in out else os.path.abspath(out)
        self.endpoint, self.group_rows, self.file_bytes, self.builder = endpoint, group_rows, file_mb << 20, builder
        self.blobs = [c for c, t in schema.items() if isinstance(t, _BLOB_TYPES)]
        derived = {c: k for c, t in schema.items() if (k := _kind_of(t)) is not None}
        self.kinds = {**derived, **dict(kinds or {})}
        self.schema = dict(schema)
        if not overwrite and _exists(self.out, endpoint):
            raise FileExistsError(f"{self.out} already holds a dataset (overwrite=True replaces it)")
        if "://" not in self.out:
            os.makedirs(os.path.join(self.out, "data"), exist_ok=True)
        self._pending: list[list[bytes]] = []  # per row: its blob values
        self._groups: list[list[tuple[list[bytes], bytes, bytes]]] = []  # (per column: the rows' values, offsets, valid)
        self._group_rows: list[int] = []
        self._size = 0
        self._loc: dict[str, list[list[int]]] = {c: [[], [], []] for c in self.blobs}
        self._objects: list[str] = []
        self._scalars: dict[str, list[Any]] = {c: [] for c, t in schema.items() if not isinstance(t, _BLOB_TYPES)}
        # The first image column's sizes, as width / height columns (as forebay.index.files records them), so the
        # image lane knows the images' sizes without reading them: unless the schema has those columns itself.
        self._sized = next((c for c in self.blobs if (k := self.kinds.get(c)) is not None and k.role is Role.IMAGE
                            and k.codec in (Codec.PNG, Codec.JPEG, Codec.FBZC)), None)
        if self._sized is not None and {"width", "height"} & set(schema):
            self._sized = None
        if self._sized is not None:
            self._scalars.update(width=[], height=[])
        self.rows = 0

    def write(self, batch: Mapping[str, Any]) -> None:
        """Append rows: column name to its values (every schema column, the same number of values each).

        Raises:
            ValueError: A column is missing, unknown, or has another number of values."""
        missing = set(self.schema) - set(batch)
        extra = set(batch) - set(self.schema)
        if missing or extra:
            raise ValueError(f"write: missing columns {sorted(missing)}, unknown {sorted(extra)}")
        n = {len(v) for v in batch.values()}
        if len(n) != 1:
            raise ValueError(f"write: columns of different lengths {sorted(n)}")
        k = n.pop()
        for c, t in self.schema.items():
            if not isinstance(t, _BLOB_TYPES):
                self._scalars[c].extend(_values(c, t, batch[c]))
        cols = [[_blob_value(c, self.schema[c], v) for v in batch[c]] for c in self.blobs]
        if self._sized is not None:
            from forebay import _forebay

            for v in cols[self.blobs.index(self._sized)]:
                w, h = _forebay.image_size(v) if v else (0, 0)
                self._scalars["width"].append(w)
                self._scalars["height"].append(h)
        for i in range(k):
            self._pending.append([col[i] for col in cols])
            if len(self._pending) == self.group_rows:
                self._group()
        self.rows += k

    def _group(self) -> None:
        if not self._pending:
            return
        group = []
        for ci in range(len(self.blobs)):
            vals = [r[ci] for r in self._pending]
            offs = np.zeros(len(vals) + 1, np.int64)
            np.cumsum([len(v) for v in vals], out=offs[1:])
            group.append((vals, offs.tobytes(), b""))
            self._size += int(offs[-1])
        self._groups.append(group)
        self._group_rows.append(len(self._pending))
        self._pending = []
        if self._size >= self.file_bytes:
            self._flush()

    def _flush(self) -> None:
        from forebay import _forebay

        if not self._groups:
            return
        if self.blobs:
            path = f"{self.out.rstrip('/')}/data/part-{len(self._objects):05d}.arrow"
            _, ranges = _forebay.media_write(self.blobs, self._groups, path, self.endpoint)  # (written in Rust)
            for ci, c in enumerate(self.blobs):
                offs = np.frombuffer(ranges[ci][0], np.uint64).astype(np.int64).tolist()
                lens = np.frombuffer(ranges[ci][1], np.uint64).astype(np.int64).tolist()
                self._loc[c][0].extend([len(self._objects)] * len(offs))
                self._loc[c][1].extend(offs)
                self._loc[c][2].extend(lens)
            self._objects.append(M.object_name(path))
        self._groups, self._group_rows, self._size = [], [], 0

    def finish(self) -> int:
        """Write the remaining media and the manifest.

        Returns:
            Rows written.

        Raises:
            ValueError: No rows were written."""
        if not self.rows:
            raise ValueError(f"{self.out}: no rows written")
        self._group()
        self._flush()
        blobs = {c: (v[0], v[1], v[2]) for c, v in self._loc.items()}
        types = {**self.schema, **({"width": np.int64, "height": np.int64} if self._sized is not None else {})}
        scalars = {c: (v if isinstance(types[c], List) or types[c] is str else _numbers(v, types[c]))
                   for c, v in self._scalars.items()}
        M.write_manifest(self.out, blobs, scalars, self._objects, self.builder, None, self.endpoint,
                         self.kinds or None, group_rows=self.group_rows if self.blobs else None)
        return self.rows

    def __enter__(self) -> Writer:
        return self

    def __exit__(self, kind: object, *_: object) -> None:
        if kind is None:
            self.finish()


def write(out: str, schema: Mapping[str, ColumnType], batches: Iterable[Mapping[str, Any]],
          endpoint: str | None = None, group_rows: int = 64, file_mb: int = 1024, overwrite: bool = False,
          builder: str = "forebay.writer", kinds: Mapping[str, Kind] | None = None) -> int:
    """Write a dataset from an iterable of batches (see `Writer`).

    Returns:
        Rows written."""
    w = Writer(out, schema, endpoint, group_rows, file_mb, overwrite, builder, kinds)
    for b in batches:
        w.write(b)
    return w.finish()


def _exists(out: str, endpoint: str | None) -> bool:
    try:
        M.read_meta(f"{out.rstrip('/')}/_forebay", endpoint)
    except (FileNotFoundError, ValueError):
        return False
    return True


def _numbers(vals: list[Any], t: ColumnType) -> Any:
    """A number column in its dtype; with missing values (None), float64 with NaN."""
    if any(v is None for v in vals):
        return np.asarray([np.nan if v is None else float(v) for v in vals], np.float64)
    return np.asarray(vals, np.dtype(t))


def _values(name: str, t: ColumnType, values: Any) -> list[Any]:
    """A batch of a non-blob column as manifest values."""
    if isinstance(t, List):
        return [np.asarray([] if v is None else v, t.dtype) for v in values]
    if t is str:
        return [None if v is None else str(v) for v in values]
    vals: list[Any] = values.tolist() if isinstance(values, np.ndarray) else list(values)
    # (missing numbers stay None here: `finish` stores the column as float64 with NaN, the manifest's convention)
    return vals


__all__ = ["Blob", "ColumnType", "Image", "List", "LossMask", "Tensor", "Tokens", "Volume", "Writer", "build_pack", "decode_blob", "encode_blob", "write"]


def build_pack(root: str, out: str, shuffle_seed: int | None = 0) -> int:
    """Pack an ImageFolder tree (one directory per class) into `out`: `images.pack` + `images.idx`.

    Args:
        root: The ImageFolder directory.
        out: Output directory.
        shuffle_seed: Seed of the random order the images are written in; `None`: not shuffled.

    Returns:
        The number of images packed."""
    return _forebay.build_pack(root, out, shuffle_seed)


def encode_blob(data: ArrayLike, filter: BlobFilter | None = None, chunk: int = 32 << 10, level: int = 3) -> bytes:
    """Encode an array as an FBZC blob: lossless, and chunked so that nvCOMP on the GPU, or the CPU, can decompress it.

    Args:
        data: The array.
        filter: The `forebay.BlobFilter`. `None` chooses from the data: `uint8 [H, W, 3]` images get `RGB8`, to be read
            with `.image(format=forebay.ImageFormat.FBZC)`; dtypes of more than one byte get `SHUFFLE` by element
            size, such as float32 optical flow stored as a clips extra with `codec=forebay.Codec.FBZC`; anything else
            gets `NONE`.
        chunk: The chunk size, in bytes.
        level: The zstd level. 3 encodes quickly; 19 is about 10% smaller for images and much slower to encode.

    Returns:
        The blob."""
    import numpy as np

    from forebay import _forebay

    a = np.ascontiguousarray(data)
    if filter is None:
        if a.dtype == np.uint8 and a.ndim == 3 and a.shape[2] == 3:
            filter = BlobFilter.RGB8
        elif a.dtype.itemsize > 1:
            filter = BlobFilter.SHUFFLE
        else:
            filter = BlobFilter.NONE
    filter = BlobFilter.of(filter, "encode_blob(filter=)")
    h, w = (a.shape[0], a.shape[1]) if filter is BlobFilter.RGB8 else (0, 0)
    return _forebay.encode_blob(a.tobytes(), filter.value, a.dtype.itemsize if filter is BlobFilter.SHUFFLE else 0,
                                w, h, chunk, level)


def decode_blob(blob: bytes) -> bytes:
    """Decode an FBZC blob on the CPU.

    Args:
        blob: A blob from [`encode_blob`][forebay.writer.encode_blob].

    Returns:
        The raw bytes; reshape with the dtype / shape you stored."""
    from forebay import _forebay

    return _forebay.decode_blob(blob)
