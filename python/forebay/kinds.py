"""Column kinds: what a blob column holds, as three independent parts.

New data types compose from the parts instead of being enumerated:

- codec: how the bytes decode: jpeg / png / webp / avif / fbzc / raw (dtype, shape) / npy / h264 / hevc /
  flac / wav / aac / utf8 / opaque;
- role: how the column behaves under joint geometric transforms (`forebay.geometric`): image
  (resampled), mask (nearest), vector_field (resampled; values scale with the resize, negate on a
  flip: optical flow, normals), depth (resampled, values kept), points / boxes (coordinates mapped),
  none (labels, embeddings, text: untouched);
- layout: dtype and shape for raw tensors (`None`: variable / decoded).

The indexers write inferred defaults into the manifest (meta.json "kinds": `.jpg` -> jpeg image, `.flo`
-> raw float32 vector_field after its 12-byte header, `.npy` -> npy, ...). `set_kinds(ds, {...})`
records corrections in `<dataset>/_forebay/kinds.json` (the manifest is untouched); `kinds(ds)` merges
both. Lanes pick decoders by codec, `forebay.geometric` picks transforms by role, a bake picks
transcodes by kind (lossless for masks / flow, ...). Unknown data stays `opaque` (bytes for `.python()`).
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from forebay._typing import JSON
from forebay.options import Codec, DType, Role, dtype_of

if TYPE_CHECKING:
    from forebay import Dataset, Pack

IMAGE_CODECS = (Codec.JPEG, Codec.PNG, Codec.WEBP, Codec.FBZC, Codec.AVIF)
"""The codecs that decode to an image."""


@dataclass(frozen=True)
class Kind:
    """What a column holds: how its bytes decode, how it transforms, and (raw tensors) its layout.

    Args:
        codec: How the bytes decode ([`fb.Codec`][forebay.Codec]).
        role: How the column behaves under joint geometric transforms ([`fb.Role`][forebay.Role]).
        dtype: Element type of a raw tensor: an [`fb.DType`][forebay.DType] or a NumPy / torch / JAX dtype.
            `None`: variable or decoded.
        shape: Shape of a raw tensor. `None`: variable or decoded.

    Raises:
        TypeError: `codec`, `role` or `dtype` is a string or of the wrong type.
    """
    codec: Codec = Codec.OPAQUE
    role: Role = Role.NONE
    dtype: DType | None = None
    shape: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "codec", Codec.of(self.codec, "Kind(codec=)"))
        object.__setattr__(self, "role", Role.of(self.role, "Kind(role=)"))
        if self.dtype is not None:
            object.__setattr__(self, "dtype", dtype_of(self.dtype, "Kind(dtype=)"))

    def as_dict(self) -> JSON:
        """The JSON form of the kind, with wire names (meta.json / kinds.json)."""
        return {"codec": self.codec.value, "role": self.role.value,
                "dtype": None if self.dtype is None else self.dtype.value,
                "shape": None if self.shape is None else list(self.shape)}

    @staticmethod
    def from_dict(d: Mapping[str, Any]) -> "Kind":
        """The kind of its JSON form (`as_dict`'s inverse); missing keys take the defaults.

        Args:
            d: A mapping with wire names, as read from meta.json / kinds.json.
        """
        return Kind(Codec(d.get("codec", "opaque")), Role(d.get("role", "none")),
                    None if d.get("dtype") is None else DType(d["dtype"]),
                    None if d.get("shape") is None else tuple(d["shape"]))


_BY_EXT = {
    "jpg": Kind(Codec.JPEG, Role.IMAGE), "jpeg": Kind(Codec.JPEG, Role.IMAGE), "png": Kind(Codec.PNG, Role.IMAGE),
    "avif": Kind(Codec.AVIF, Role.IMAGE),
    "webp": Kind(Codec.WEBP, Role.IMAGE), "fbzc": Kind(Codec.FBZC, Role.IMAGE),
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
        return Kind(Codec.OPAQUE)  # the whole file (header + payload): only a .python() reader knows it
    return k


def _read_json(uri: str, name: str, endpoint: str | None = None) -> JSON | None:
    from forebay.tools import _manifest as M

    try:
        with M.open_ranged(uri.rstrip("/") + "/_forebay/" + name, endpoint) as f:
            d: JSON = json.loads(f.read())
            return d
    except (FileNotFoundError, OSError):
        return None
    except Exception as e:  # noqa: BLE001 (missing object on a store / server)
        if "404" in str(e) or "NoSuchKey" in str(e) or "not found" in str(e).lower():
            return None
        raise


def kinds(ds: "str | Dataset | Pack") -> dict[str, Kind]:
    """The kinds of a dataset's columns: the manifest's inferred kinds, overridden by `set_kinds`.

    Args:
        ds: A dataset or pack, or its URI.

    Returns:
        `{column: Kind}`.
    """
    uri = ds if isinstance(ds, str) else ds.uri
    endpoint = None if isinstance(ds, str) else getattr(ds, "endpoint", None)
    meta = _read_json(uri, "meta.json", endpoint) or {}
    out = {c: Kind.from_dict(d) for c, d in (meta.get("kinds") or {}).items()}
    over = _read_json(uri, "kinds.json", endpoint) or {}
    out.update({c: Kind.from_dict(d) for c, d in over.items()})
    return out


def set_kinds(ds: "str | Dataset | Pack", mapping: Mapping[str, Kind]) -> dict[str, Kind]:
    """Record kinds for columns in `<dataset>/_forebay/kinds.json`, merged with the ones recorded before.

    Args:
        ds: A dataset or pack, or its URI (local or `s3://`; `http` is read-only).
        mapping: `{column: Kind}` to record.

    Returns:
        `kinds(ds)`, after the update.

    Raises:
        TypeError: A value of `mapping` is not an `fb.Kind`.
        ValueError: The dataset is read-only (`http`).
    """
    from forebay.tools import _manifest as M

    uri = ds if isinstance(ds, str) else ds.uri
    endpoint = None if isinstance(ds, str) else getattr(ds, "endpoint", None)
    cur = _read_json(uri, "kinds.json", endpoint) or {}
    for c, k in mapping.items():
        if not isinstance(k, Kind):
            raise TypeError(f"set_kinds: {c!r} -> {k!r}: pass an fb.Kind")
    cur.update({c: k.as_dict() for c, k in mapping.items()})
    data = json.dumps(cur, indent=1).encode()
    scheme, store, key = M.split(uri)
    if scheme == "file":
        import os

        os.makedirs(os.path.join(key, "_forebay"), exist_ok=True)
        with open(os.path.join(key, "_forebay", "kinds.json"), "wb") as f:
            f.write(data)
    elif scheme == "s3":
        with M._pa_fs("s3", endpoint).open_output_stream(f"{store}/{key.rstrip('/')}/_forebay/kinds.json") as f:
            f.write(data)
    else:
        raise ValueError(f"{uri}: read-only (http): write kinds.json next to the manifest yourself")
    return kinds(ds)
