"""Column kinds: what a blob column holds, as three independent parts, so new data types compose
instead of being enumerated:

- codec: how the bytes decode: jpeg / png / webp / avif / fbzc / raw (dtype, shape) / npy / h264 / hevc /
  flac / wav / aac / utf8 / opaque;
- role: how the column behaves under joint geometric transforms (forebay.geometric): image
  (resampled), mask (nearest), vector_field (resampled; values scale with the resize, negate on a
  flip: optical flow, normals), depth (resampled, values kept), points / boxes (coordinates mapped),
  none (labels, embeddings, text: untouched);
- layout: dtype and shape for raw tensors (None: variable / decoded).

The indexers write inferred defaults into the manifest (meta.json "kinds": .jpg -> jpeg image, .flo
-> raw float32 vector_field after its 12-byte header, .npy -> npy, ...). set_kinds(ds, {...})
records corrections in <dataset>/_forebay/kinds.json (the manifest is untouched); kinds(ds) merges
both. Lanes pick decoders by codec, forebay.geometric picks transforms by role, a bake picks
transcodes by kind (lossless for masks / flow, ...). Unknown data stays `opaque` (bytes for .python()).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

ROLES = ("image", "mask", "vector_field", "depth", "points", "points_index", "boxes", "none")
IMAGE_CODECS = ("jpeg", "png", "webp", "fbzc", "avif")


@dataclass(frozen=True)
class Kind:
    codec: str = "opaque"
    role: str = "none"
    dtype: str | None = None
    shape: tuple | None = None

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError(f"role {self.role!r}: one of {ROLES}")

    def as_dict(self) -> dict:
        d = asdict(self)
        if d["shape"] is not None:
            d["shape"] = list(d["shape"])
        return d

    @staticmethod
    def from_dict(d: dict) -> "Kind":
        return Kind(d.get("codec", "opaque"), d.get("role", "none"), d.get("dtype"),
                    None if d.get("shape") is None else tuple(d["shape"]))


_BY_EXT = {
    "jpg": Kind("jpeg", "image"), "jpeg": Kind("jpeg", "image"), "png": Kind("png", "image"),
    "avif": Kind("avif", "image"),
    "webp": Kind("webp", "image"), "fbzc": Kind("fbzc", "image"),
    "flo": Kind("raw", "vector_field", "float32"), "npy": Kind("npy"), "mp4": Kind("h264"),
    "mkv": Kind("h264"), "flac": Kind("flac"), "wav": Kind("wav"), "m4a": Kind("aac"),
    "txt": Kind("utf8"), "json": Kind("utf8"), "pfm": Kind("raw", "depth", "float32"),
}


def infer(path_or_ext: str, offset: int = 0) -> Kind:
    """The default kind of a file by its extension (opaque when unknown). A .flo read at offset 12
    is its raw float32 payload."""
    ext = path_or_ext.rsplit("/", 1)[-1].rsplit(".", 1)[-1].lower()
    k = _BY_EXT.get(ext, Kind())
    if ext == "flo" and offset != 12:
        return Kind("opaque")  # the whole file (header + payload): only a .python() reader knows it
    return k


def _read_json(uri: str, name: str, endpoint=None):
    from forebay.tools import _manifest as M

    try:
        with M.open_ranged(uri.rstrip("/") + "/_forebay/" + name, endpoint) as f:
            return json.loads(f.read())
    except (FileNotFoundError, OSError):
        return None
    except Exception as e:  # noqa: BLE001 (missing object on a store / server)
        if "404" in str(e) or "NoSuchKey" in str(e) or "not found" in str(e).lower():
            return None
        raise


def kinds(ds) -> dict:
    """{column: Kind} of a dataset: the manifest's inferred kinds, overridden by set_kinds."""
    uri = ds if isinstance(ds, str) else ds.uri
    endpoint = None if isinstance(ds, str) else getattr(ds, "endpoint", None)
    meta = _read_json(uri, "meta.json", endpoint) or {}
    out = {c: Kind.from_dict(d) for c, d in (meta.get("kinds") or {}).items()}
    over = _read_json(uri, "kinds.json", endpoint) or {}
    out.update({c: Kind.from_dict(d) for c, d in over.items()})
    return out


def set_kinds(ds, mapping: dict) -> dict:
    """Record kinds for columns ({column: Kind}) in <dataset>/_forebay/kinds.json (merged with the
    ones recorded before). Returns kinds(ds)."""
    from forebay.tools import _manifest as M

    uri = ds if isinstance(ds, str) else ds.uri
    endpoint = None if isinstance(ds, str) else getattr(ds, "endpoint", None)
    cur = _read_json(uri, "kinds.json", endpoint) or {}
    cur.update({c: (k.as_dict() if isinstance(k, Kind) else Kind(**k).as_dict()) for c, k in mapping.items()})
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
