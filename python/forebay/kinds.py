"""Column kinds: what a blob column holds, as three independent parts.

New data types compose from the parts instead of being enumerated:

- codec: how the bytes decode: jpeg / png / webp / avif / tiff / jpeg2000 / fbzc / raw (dtype, shape) / npy / h264 / hevc /
  flac / wav / aac / utf8 / opaque;
- role: how the column behaves under joint geometric transforms (`forebay.geometric`): image
  (resampled), mask (nearest), vector_field (resampled; values scale with the resize, negate on a
  flip: optical flow, normals), depth (resampled, values kept), points / boxes (coordinates mapped),
  none (labels, embeddings, text: untouched);
- layout: dtype and shape for raw tensors (`None`: variable / decoded).

The indexers write inferred defaults into the manifest (columns.arrow: `.jpg` -> jpeg image, `.flo`
-> raw float32 vector_field after its 12-byte header, a whole `.npy` file -> raw rows of its dtype after its
header, ...). `set_kinds(ds, {...})`
records corrections as `kinds.arrow` in a new manifest version; `kinds(ds)` merges
both. Lanes pick decoders by codec, `forebay.geometric` picks transforms by role, a primed dataset picks
transcodes by kind (lossless for masks / flow, ...). Unknown data stays `opaque` (bytes for `forebay.Bytes` or `forebay.Python`).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from forebay._typing import JSON
from forebay.options import Codec, DType, Role, dtype_of

if TYPE_CHECKING:
    from forebay import Dataset, Pack

IMAGE_CODECS = (Codec.JPEG, Codec.PNG, Codec.WEBP, Codec.FBZC, Codec.AVIF, Codec.TIFF, Codec.JPEG2000)
"""The codecs that decode to an image."""


@dataclass(frozen=True)
class Kind:
    """Describe what a column holds, so that forebay knows how to decode and transform it.

    ```python
    # The "mask" column holds PNG label maps: never blend their values when resizing.
    mask = forebay.kinds.Kind(forebay.Codec.PNG, forebay.Role.MASK)
    forebay.kinds.set_kinds(ds, {"mask": mask})
    ```

    Args:
        codec: The format of the bytes.
        role: How the column follows the image's crops, flips and resizes.
        dtype: For raw tensors, the type of the elements. `None` when it varies or the codec defines it.
        shape: For raw tensors, the shape. `None` when it varies or the codec defines it. The first axis may be
            `None` when each row has its own length: `(None, 16)` is any number of rows of 16.

    Raises:
        TypeError: An argument has the wrong type, such as a string.
        ValueError: An axis of `shape` past the first is `None`."""
    codec: Codec = Codec.OPAQUE
    role: Role = Role.NONE
    dtype: DType | None = None
    shape: tuple[int | None, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "codec", Codec.of(self.codec, "Kind(codec=)"))
        object.__setattr__(self, "role", Role.of(self.role, "Kind(role=)"))
        if self.dtype is not None:
            object.__setattr__(self, "dtype", dtype_of(self.dtype, "Kind(dtype=)"))
        if self.shape is not None:
            shape = tuple(None if d is None else int(d) for d in self.shape)
            if None in shape[1:]:
                raise ValueError(f"Kind(shape={shape}): only the first axis may be ragged (None)")
            object.__setattr__(self, "shape", shape)

    def as_dict(self) -> JSON:
        """The dict form of the kind, with wire names (as columns.arrow / kinds.arrow store it)."""
        return {"codec": self.codec.value, "role": self.role.value,
                "dtype": None if self.dtype is None else self.dtype.value,
                "shape": None if self.shape is None else list(self.shape)}

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "Kind":
        """The kind of its JSON form (`as_dict`'s inverse); missing keys take the defaults.

        Args:
            d: A mapping with wire names, as columns.arrow / kinds.arrow store it.
        """
        return Kind(Codec(d.get("codec", "opaque")), Role(d.get("role", "none")),
                    None if d.get("dtype") is None else DType(d["dtype"]),
                    None if d.get("shape") is None else tuple(d["shape"]))


_BY_EXT = {
    "jpg": Kind(Codec.JPEG, Role.IMAGE), "jpeg": Kind(Codec.JPEG, Role.IMAGE), "png": Kind(Codec.PNG, Role.IMAGE),
    "avif": Kind(Codec.AVIF, Role.IMAGE),
    "webp": Kind(Codec.WEBP, Role.IMAGE), "fbzc": Kind(Codec.FBZC, Role.IMAGE),
    "tif": Kind(Codec.TIFF, Role.IMAGE), "tiff": Kind(Codec.TIFF, Role.IMAGE),
    "jp2": Kind(Codec.JPEG2000, Role.IMAGE), "j2k": Kind(Codec.JPEG2000, Role.IMAGE),
    "j2c": Kind(Codec.JPEG2000, Role.IMAGE),
    "flo": Kind(Codec.RAW, Role.VECTOR_FIELD, DType.FLOAT32), "npy": Kind(Codec.NPY), "mp4": Kind(Codec.H264),
    "mkv": Kind(Codec.H264), "flac": Kind(Codec.FLAC), "wav": Kind(Codec.WAV), "m4a": Kind(Codec.AAC),
    "txt": Kind(Codec.UTF8), "json": Kind(Codec.UTF8), "pfm": Kind(Codec.RAW, Role.DEPTH, DType.FLOAT32),
}


def infer(path_or_ext: str, offset: int = 0) -> Kind:
    """The default kind of a file by its extension (opaque when unknown).

    Args:
        path_or_ext: A path or an extension.
        offset: Where in the file the column's bytes start. A `.flo` read at offset 12 is its raw float32
            payload; at any other offset it is opaque (the whole file).

    Returns:
        The inferred `Kind`.
    """
    ext = path_or_ext.rsplit("/", 1)[-1].rsplit(".", 1)[-1].lower()
    k = _BY_EXT.get(ext, Kind())
    if ext == "flo" and offset != 12:
        return Kind(Codec.OPAQUE)  # the whole file (header + payload): only a forebay.Python reader knows it
    return k


def kinds(ds: "str | Dataset | Pack", endpoint: str | None = None) -> dict[str, Kind]:
    """Return the kind of each column of a dataset.

    forebay works them out from file extensions when it indexes a dataset. Those you record with
    [`set_kinds`][forebay.kinds.set_kinds] take precedence.

    Args:
        ds: The dataset, or its location.
        endpoint: The URL of an S3-compatible service, if `ds` is a location on one.

    Returns:
        `{column: Kind}`."""
    from forebay.tools import _manifest as M

    uri = ds if isinstance(ds, str) else ds.uri
    endpoint = endpoint if isinstance(ds, str) else getattr(ds, "endpoint", None)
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
        return M.decode_kinds(_table.read(f"{M.manifest_path(dest, endpoint)}/{M.KINDS_FILE}", endpoint))
    except FileNotFoundError:
        return {}


def set_kinds(ds: "str | Dataset | Pack", mapping: Mapping[str, Kind]) -> dict[str, Kind]:
    """Record the kinds of some columns with the dataset.

    Other columns keep theirs. The kinds are kept when the dataset is indexed again or primed.

    Args:
        ds: The dataset, or its location. It must be writable, so not `http(s)://`.
        mapping: `{column: Kind}`.

    Returns:
        The kinds of all columns.

    Raises:
        TypeError: A value is not a `forebay.kinds.Kind`.
        ValueError: The dataset is read-only."""
    from forebay.tools import _manifest as M

    from forebay import _table

    uri = ds if isinstance(ds, str) else ds.uri
    endpoint = None if isinstance(ds, str) else getattr(ds, "endpoint", None)
    dest = uri.rstrip("/") + "/_forebay"
    for c, k in mapping.items():
        if not isinstance(k, Kind):
            raise TypeError(f"set_kinds: {c!r} -> {k!r}: pass an forebay.kinds.Kind")
    if M.split(uri)[0] in ("http", "https"):
        raise ValueError(f"{uri}: read-only (http): set kinds on a local or s3:// copy of the manifest")
    cur = _overrides(dest, endpoint)
    cur.update({c: k.as_dict() for c, k in mapping.items()})
    M.amend(dest, {M.KINDS_FILE: _table.encode(M.encode_kinds(cur))}, endpoint)
    return kinds(ds)
