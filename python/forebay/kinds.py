"""Column kinds: the format of a blob column, as independent parts.

New data types compose from the parts instead of being enumerated:

- codec: how the bytes decode: jpeg / png / webp / avif / tiff / jpeg2000 / fbzc / raw (dtype,
  shape) / npy / h264 / hevc / flac / wav / aac / utf8 / volume / zarr / opaque;
- layout: dtype and shape for raw tensors (`None`: variable / decoded).

A kind says how a column's bytes become data, never what the data is: whether a column is an
image, a mask that follows one, or optical flow is its source's `role=` and `belongs_to=` in the
pipeline (`forebay.Image`, `forebay.Tensor`), and priming takes the same declarations.

The indexers write inferred defaults into the manifest (columns.arrow: `.jpg` -> jpeg, `.flo` ->
raw float32 after its 12-byte header, a whole `.npy` file -> raw rows of its dtype after its header,
...). `set_kinds(ds, {...})` records corrections as `kinds.arrow` in a new manifest version;
`kinds(ds)` merges both. Sources pick decoders by codec. Unknown data stays `opaque` (bytes for
`forebay.Bytes` or `forebay.Python`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from forebay._typing import JSON
from forebay.options import Codec, DType, dtype_of

if TYPE_CHECKING:
    from forebay import Dataset, Pack

IMAGE_CODECS = (
    Codec.JPEG,
    Codec.PNG,
    Codec.WEBP,
    Codec.FBZC,
    Codec.AVIF,
    Codec.TIFF,
    Codec.JPEG2000,
)
"""The codecs that decode to an image."""


@dataclass(frozen=True)
class Kind:
    """Describe a column's format, so that forebay knows how to decode it.

    ```python
    # The "flow" column holds raw float32 fields of 436 x 1024 x 2.
    flow = forebay.kinds.Kind(forebay.Codec.RAW, forebay.DType.FLOAT32, (436, 1024, 2))
    forebay.kinds.set_kinds(ds, {"flow": flow})
    ```

    What the column is (an image, a mask, optical flow) is said on its source:
    `forebay.Tensor("flow", role=forebay.Role.VECTOR_FIELD, belongs_to="img1")`.

    Args:
        codec: The format of the bytes.
        dtype: For raw tensors, the type of the elements. `None` when it varies or the codec
            defines it.
        shape: For raw tensors, the shape. `None` when it varies or the codec defines it. An axis is
            `None` when each row has its own length: `(None, 16)` is any number of rows of 16, and
            `(16, None, None, None)` a latent whose frames and size vary (each row's lengths in
            `forebay.keys.dim_of(column, axis)`).

    Raises:
        TypeError: An argument has the wrong type, such as a string."""

    codec: Codec = Codec.OPAQUE
    dtype: DType | None = None
    shape: tuple[int | None, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "codec", Codec.of(self.codec, "Kind(codec=)"))
        if self.dtype is not None:
            object.__setattr__(self, "dtype", dtype_of(self.dtype, "Kind(dtype=)"))
        if self.shape is not None:
            object.__setattr__(
                self, "shape", tuple(None if d is None else int(d) for d in self.shape)
            )

    def as_dict(self) -> JSON:
        """The dict form of the kind, with wire names (as columns.arrow / kinds.arrow store it)."""
        return {
            "codec": self.codec.value,
            "dtype": None if self.dtype is None else self.dtype.value,
            "shape": None if self.shape is None else list(self.shape),
        }

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "Kind":
        """The kind of its JSON form (`as_dict`'s inverse).

        Missing keys take the defaults; other keys are ignored.

        Args:
            d: A mapping with wire names, as columns.arrow / kinds.arrow store it.
        """
        return Kind(
            Codec(d.get("codec", "opaque")),
            None if d.get("dtype") is None else DType(d["dtype"]),
            None if d.get("shape") is None else tuple(d["shape"]),
        )


_BY_EXT = {
    "jpg": Kind(Codec.JPEG),
    "jpeg": Kind(Codec.JPEG),
    "png": Kind(Codec.PNG),
    "avif": Kind(Codec.AVIF),
    "webp": Kind(Codec.WEBP),
    "fbzc": Kind(Codec.FBZC),
    "tif": Kind(Codec.TIFF),
    "tiff": Kind(Codec.TIFF),
    "jp2": Kind(Codec.JPEG2000),
    "j2k": Kind(Codec.JPEG2000),
    "j2c": Kind(Codec.JPEG2000),
    "flo": Kind(Codec.RAW, DType.FLOAT32),
    "npy": Kind(Codec.NPY),
    "mp4": Kind(Codec.H264),
    "mkv": Kind(Codec.H264),
    "flac": Kind(Codec.FLAC),
    "wav": Kind(Codec.WAV),
    "m4a": Kind(Codec.AAC),
    "txt": Kind(Codec.UTF8),
    "json": Kind(Codec.UTF8),
    "pfm": Kind(Codec.RAW, DType.FLOAT32),
}


def infer(path_or_ext: str, offset: int = 0) -> Kind:
    """The default kind of a file by its extension (opaque when unknown).

    Args:
        path_or_ext: A path or an extension.
        offset: Where in the file the column's bytes start. A `.flo` read at offset 12 is its raw
            float32 payload; at any other offset it is opaque (the whole file).

    Returns:
        The inferred `Kind`.
    """
    ext = path_or_ext.rsplit("/", 1)[-1].rsplit(".", 1)[-1].lower()
    k = _BY_EXT.get(ext, Kind())
    if ext == "flo" and offset != 12:
        # The whole file (header + payload): only a forebay.Python reader knows it.
        return Kind(Codec.OPAQUE)
    return k


def kinds(dataset: "Dataset") -> dict[str, Kind]:
    """Return the kind of each column of a dataset.

    forebay works them out from file extensions when it indexes a dataset. Those you record with
    [`set_kinds`][forebay.kinds.set_kinds] take precedence.

    Args:
        dataset: The dataset.

    Returns:
        `{column: Kind}`.

    Raises:
        TypeError: `dataset` is not a `forebay.Dataset`."""
    return _kinds_at(_dataset(dataset, "kinds").dataset_dir, dataset.endpoint)


def _dataset(ds: object, what: str) -> "Dataset":
    from forebay import Dataset

    if not isinstance(ds, Dataset):
        raise TypeError(
            f"forebay.kinds.{what}: pass a forebay.Dataset, not {type(ds).__name__} "
            "(open a directory as forebay.Dataset(dataset_dir))"
        )
    return ds


def _kinds_of(src: "Dataset | Pack") -> dict[str, Kind]:
    """`kinds` of a plan's dataset (a `Pack` has none)."""
    return _kinds_at(src._root, src.endpoint)


def _kinds_at(uri: str, endpoint: str | None) -> dict[str, Kind]:
    """`kinds` of the dataset at `uri`: the indexed kinds, then those `set_kinds` recorded."""
    from forebay.tools import _manifest as M

    dest = uri.rstrip("/") + "/_forebay"
    try:
        meta = M.read_meta(dest, endpoint)
    except FileNotFoundError:
        meta = {}
    out = {c: Kind.from_dict(d) for c, d in (meta.get("kinds") or {}).items()}
    out.update({c: Kind.from_dict(d) for c, d in _overrides(dest, endpoint).items()})
    return out


def _overrides(dest: str, endpoint: str | None) -> JSON:
    """`{column: Kind.as_dict()}` recorded by `set_kinds`, empty when there is none.

    They are the current manifest version's `kinds.arrow`."""
    from forebay import _table
    from forebay.tools import _manifest as M

    try:
        return M.decode_kinds(
            _table.read(f"{M.manifest_path(dest, endpoint)}/{M.KINDS_FILE}", endpoint)
        )
    except FileNotFoundError:
        return {}


def set_kinds(dataset: "Dataset", mapping: Mapping[str, Kind]) -> dict[str, Kind]:
    """Record the kinds of some columns with the dataset.

    Other columns keep theirs. The kinds are kept when the dataset is indexed again or primed.

    Args:
        dataset: The dataset. It must be writable, so not `http(s)://`.
        mapping: `{column: Kind}`.

    Returns:
        The kinds of all columns.

    Raises:
        TypeError: `dataset` is not a `forebay.Dataset`, or a value is not a `forebay.kinds.Kind`.
        ValueError: The dataset is read-only."""
    from forebay.tools import _manifest as M

    from forebay import _table

    uri, endpoint = _dataset(dataset, "set_kinds").dataset_dir, dataset.endpoint
    dest = uri.rstrip("/") + "/_forebay"
    for c, k in mapping.items():
        if not isinstance(k, Kind):
            raise TypeError(f"set_kinds: {c!r} -> {k!r}: pass an forebay.kinds.Kind")
    if M.split(uri)[0] in ("http", "https"):
        raise ValueError(
            f"{uri}: read-only (http): set kinds on a local or s3:// copy of the manifest"
        )
    cur = _overrides(dest, endpoint)
    cur.update({c: k.as_dict() for c, k in mapping.items()})
    M.amend(dest, {M.KINDS_FILE: _table.encode(M.encode_kinds(cur))}, endpoint)
    return kinds(dataset)
