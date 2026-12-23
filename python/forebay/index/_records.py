"""Index TFRecord (tf.Example, by feature schema) and JSONL / text-line files in place, zero copy.

    from forebay.index._records import (
        index_tfrecord, index_lines, Bytes, Int, Float, Str, FloatList,
    )
    index_tfrecord("s3://bucket/ds", "s3://bucket/ds/train-*.tfrecord", features={
        "image/encoded": Bytes("image"),             # a zero-copy blob inside the record
        "image/class/label": Int("label"),            # scalar column (attributes, forebay.Fields)
        "embedding": FloatList("emb", shape=(512,)),   # packed float32: a tensor (forebay.Tensor)
        "caption": Str("caption")})
    index_lines("s3://bucket/ds", "s3://bucket/ds/*.jsonl", fields=["caption", "url"])

TFRecord framing is [u64 length][u32 crc][data][u32 crc]; each record's tf.Example is parsed once
here (no TensorFlow or protobuf needed) to find where its features' bytes are, so the engines read
those byte ranges directly. features=None indexes whole records (a `record` blob of serialized
Example bytes, for forebay.Bytes / forebay.Python). Compressed (GZIP / ZLIB) TFRecords cannot be
ranged: refused. Lines: one row per line (a `line` blob), JSON fields optionally parsed into scalar
columns.
"""

from __future__ import annotations

import os
import struct
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from typing import IO, Any

from forebay import _manifest as M
from forebay._inputs import COMPRESSED, check_names, json_object, not_text, reading
from forebay._indexed import Indexed, resolver, written_to
from forebay._output import Reindex


@dataclass(frozen=True)
class Bytes:
    """Read the first bytes value of the named feature as a blob."""

    name: str


@dataclass(frozen=True)
class Str:
    """Decode the first bytes value of the named feature as a UTF-8 string."""

    name: str


@dataclass(frozen=True)
class Int:
    """Read the first int64 value of the named feature. Missing values are stored as -1."""

    name: str


@dataclass(frozen=True)
class Float:
    """Read the first float value of the named feature. Missing values are stored as NaN."""

    name: str


@dataclass(frozen=True)
class FloatList:
    """Index a packed list of float32 values by its byte range in the record.

    With `shape`, each list must contain exactly `prod(shape)` values. Read the
    column with `Tensor` and `forebay.DType.FLOAT32`. Omit `shape` for
    variable-length lists. The index then records each list's element count."""

    name: str
    _: KW_ONLY
    shape: tuple[int, ...] | None = None


#: The kind of feature that each spec reads.
_KINDS: dict[type, tuple[str, ...]] = {
    Bytes: ("bytes",),
    Str: ("bytes",),
    Int: ("int64",),
    Float: ("float",),
    FloatList: ("float",),
}
_HOLDS = {"bytes": "bytes", "int64": "integers", "float": "floats"}


def _varint(b: bytes, i: int) -> tuple[int, int]:
    r, s = 0, 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << s
        if c < 0x80:
            return r, i
        s += 7


def _fields(b: bytes, i: int, end: int) -> Iterator[tuple[int, int, int, int, int | None]]:
    """(field number, wire type, payload start, payload end, varint value) of a message's fields."""
    while i < end:
        tag, i = _varint(b, i)
        f, wt = tag >> 3, tag & 7
        if wt == 0:
            v, j = _varint(b, i)
            yield f, wt, i, j, v
            i = j
        elif wt == 2:
            n, i = _varint(b, i)
            yield f, wt, i, i + n, None
            i += n
        elif wt == 5:
            yield f, wt, i, i + 4, None
            i += 4
        elif wt == 1:
            yield f, wt, i, i + 8, None
            i += 8
        else:
            raise ValueError(f"unsupported protobuf wire type {wt}")


# The value's type depends on the kind, as described.
def parse_example(
    b: bytes,
) -> dict[str, tuple[str, Any]]:
    """Find where the features of a serialised `tf.Example` lie in its bytes.

    Returns `{feature key: (kind, value)}`, where the value depends on the kind:

    - `"bytes"`: a list of `(start, end)` byte ranges in `b`, one for each value;
    - `"float"`: `("packed", start, end)` for a packed list, or a list of the float values;
    - `"int64"`: a list of the integer values."""
    out: dict[str, tuple[str, Any]] = {}
    for f, wt, a, z, _ in _fields(b, 0, len(b)):
        # Example.features.
        if f != 1 or wt != 2:
            continue
        for f2, wt2, a2, z2, _ in _fields(b, a, z):
            # A Features.feature map entry.
            if f2 != 1 or wt2 != 2:
                continue
            key, val = None, None
            for f3, wt3, a3, z3, _ in _fields(b, a2, z2):
                if f3 == 1:
                    key = b[a3:z3].decode()
                elif f3 == 2:
                    val = (a3, z3)
            if key is None or val is None:
                continue
            # Feature oneof: 1 bytes, 2 float, 3 int64.
            for kind, _, a4, z4, _ in _fields(b, *val):
                if kind == 1:
                    out[key] = (
                        "bytes",
                        [(a5, z5) for ff, _, a5, z5, _ in _fields(b, a4, z4) if ff == 1],
                    )
                elif kind == 2:
                    packed = [
                        (a5, z5) for ff, w5, a5, z5, _ in _fields(b, a4, z4) if ff == 1 and w5 == 2
                    ]
                    if packed:
                        out[key] = ("float", ("packed",) + packed[0])
                    else:
                        out[key] = (
                            "float",
                            [
                                struct.unpack("<f", b[a5:z5])[0]
                                for ff, w5, a5, z5, _ in _fields(b, a4, z4)
                                if ff == 1 and w5 == 5
                            ],
                        )
                elif kind == 3:
                    vals: list[int] = []
                    for ff, w5, a5, z5, v in _fields(b, a4, z4):
                        if ff != 1:
                            continue
                        if w5 == 0:
                            # Varints carry a value.
                            assert v is not None
                            vals.append(v - (1 << 64) if v >= 1 << 63 else v)
                        else:
                            j = a5
                            while j < z5:
                                v, j = _varint(b, j)
                                vals.append(v - (1 << 64) if v >= 1 << 63 else v)
                    out[key] = ("int64", vals)
    return out


def _records(f: IO[bytes], name: str) -> Iterator[tuple[int, int]]:
    """(data offset, length) of every record of the TFRecord file `name`.

    Raises:
        ValueError: The file ends inside a record, or is not a TFRecord file."""
    size, pos = f.seek(0, os.SEEK_END), 0
    f.seek(0)
    while True:
        h = f.read(12)
        if not h:
            return
        if len(h) < 12:
            raise ValueError(f"{name}: ends inside the header of a record, at byte {pos}")
        (n,) = struct.unpack("<Q", h[:8])
        if pos + 12 + n + 4 > size:
            raise ValueError(
                f"{name}: the record at byte {pos} ends past the end of the file, so the "
                "file was cut short or is no TFRecord file"
            )
        yield pos + 12, n
        pos += 12 + n + 4
        f.seek(pos)


def index_tfrecord(
    manifest_dir: str | os.PathLike[str],
    file_paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    features: Mapping[str, Bytes | Str | Int | Float | FloatList] | None = None,
    root_dir: str | os.PathLike[str] | None = None,
    endpoint: str | None = None,
    overwrite: bool = False,
) -> Indexed:
    """Index TFRecord files in place, with one row per record.

    Each record's `tf.Example` is parsed once, without TensorFlow or protobuf, to find the byte
    ranges of its features, so the engines later read those ranges directly. The files must be
    uncompressed, because a compressed file cannot be read by range.

    Args:
        manifest_dir: Where to write the manifest: a directory, or an `s3://` prefix.
        file_paths: A glob, or a list of TFRecord files, in the store of `root_dir`. Relative
            ones start from `root_dir`, or from the working directory without it.
        features: `{feature key: spec}`, where each spec is a `Bytes`, `Str`, `Int`, `Float` or
            `FloatList` that names the column it becomes. `None` indexes whole records, as a
            `record` blob of serialised `tf.Example` bytes, for `Python`.
        root_dir: Where relative paths and patterns start: a directory, or an `s3://` or
            `http(s)://` prefix. Absolute paths and URLs ignore it. `None` starts from the working
            directory. All files must be in its store, or in that of `manifest_dir` with `None`.
        endpoint: The object-store endpoint for `s3://` paths.
        overwrite: Replace a dataset that `forebay.ingest`, `forebay.writer` or `forebay.prime`
            wrote at `manifest_dir`, and delete those of its files that the new manifest does not
            name. An indexed dataset gets a new version without it.

    Returns:
        An `Indexed`: the indexed data as `.dataset`, ready for `forebay.Plan`, and the manifest
        version written as `.manifest_path`.

    Raises:
        FileExistsError: `manifest_dir` holds a dataset with files of its own, and `overwrite` is
            false.
        ValueError: No files match `file_paths`, a file is GZIP-compressed, a feature holds
            another type than its spec reads, or a `FloatList` feature is not packed or does not
            have `prod(shape)` values."""
    from forebay.index._files import _paths

    dataset_uri, out = written_to(manifest_dir, root_dir)
    place = Reindex("forebay.index.tfrecord", manifest_dir, overwrite, endpoint)
    resolve = resolver(manifest_dir, root_dir)
    uris = _paths("forebay.index.tfrecord", file_paths, resolve, endpoint, manifest_dir)
    M.check_same_store(dataset_uri, uris)
    blobs: dict[str, tuple[list[int], list[int], list[int]]] = {}
    scalars: dict[str, list[Any]] = {"source": []}
    specs = features or {}
    for spec in specs.values():
        if isinstance(spec, (Bytes, FloatList)):
            blobs[spec.name] = ([], [], [])
            if isinstance(spec, FloatList) and spec.shape is None:
                scalars[spec.name + "_len"] = []
        else:
            scalars[spec.name] = []
    if features is None:
        blobs["record"] = ([], [], [])
    # The features that any record has.
    seen: dict[str, None] = {}
    for oi, u in enumerate(uris):
        with M.open_ranged(u, endpoint) as f:
            magic = f.read(2)
            f.seek(0)
            if magic == b"\x1f\x8b":
                raise ValueError(
                    f"{u}: GZIP-compressed TFRecords cannot be read by range; "
                    "write them uncompressed"
                )
            for k, (off, n) in enumerate(_records(f, u)):
                scalars["source"].append(f"{u}#{k}")
                if features is None:
                    for x, v in zip(blobs["record"], (oi, off, n)):
                        x.append(v)
                    continue
                f.seek(off)
                rec = f.read(n)
                f.seek(off + n + 4)
                with reading(f"{u} record {k}", "a tf.Example"):
                    ex = parse_example(rec)
                seen.update(dict.fromkeys(ex))
                for key, spec in specs.items():
                    kind, val = ex.get(key, (None, None))
                    if val and kind is not None and kind not in _KINDS[type(spec)]:
                        raise ValueError(
                            f"{u} record {k}: the feature {key!r} holds {_HOLDS[kind]}. Read it as "
                            + " or ".join(
                                f"forebay.index.{t.__name__}({spec.name!r})"
                                for t, kinds in _KINDS.items()
                                if kind in kinds and t is not FloatList
                            )
                        )
                    if isinstance(spec, Bytes):
                        a, z = val[0] if kind == "bytes" and val else (0, 0)
                        loc = (oi, off + a, z - a) if z > a else (0, 0, 0)
                        for x, v in zip(blobs[spec.name], loc):
                            x.append(v)
                    elif isinstance(spec, Str):
                        scalars[spec.name].append(
                            rec[val[0][0] : val[0][1]].decode() if kind == "bytes" and val else None
                        )
                    elif isinstance(spec, Int):
                        scalars[spec.name].append(int(val[0]) if kind == "int64" and val else -1)
                    elif isinstance(spec, Float):
                        fv: float | None = None
                        if kind == "float":
                            fv = (
                                struct.unpack("<f", rec[val[1] : val[1] + 4])[0]
                                if isinstance(val, tuple)
                                else (val[0] if val else None)
                            )
                        scalars[spec.name].append(float("nan") if fv is None else fv)
                    elif isinstance(spec, FloatList):
                        if kind == "float" and isinstance(val, tuple):
                            a, z = val[1], val[2]
                        elif kind == "float" and not val:
                            a = z = 0
                        elif kind is None:
                            a = z = 0
                        else:
                            raise ValueError(f"{u} record {k}: {key} is not a packed float list")
                        cnt = (z - a) // 4
                        if spec.shape is not None:
                            want = 1
                            for d in spec.shape:
                                want *= d
                            if cnt != want:
                                raise ValueError(
                                    f"{u} record {k}: {key} has {cnt} floats, shape {spec.shape} "
                                    f"wants {want} (use FloatList without shape for ragged)"
                                )
                        else:
                            scalars[spec.name + "_len"].append(cnt)
                        for x, v in zip(
                            blobs[spec.name], (oi, off + a, z - a) if z > a else (0, 0, 0)
                        ):
                            x.append(v)
    if scalars["source"]:
        check_names("forebay.index.tfrecord(features=)", specs, seen, "any record")
    from forebay.kinds import Kind
    from forebay.options import Codec, DType

    kinds: dict[str, Kind] = {}
    for spec in specs.values():
        if isinstance(spec, Bytes):
            kinds[spec.name] = Kind(Codec.AUTO) if spec.name == "image" else Kind(Codec.OPAQUE)
        elif isinstance(spec, FloatList):
            kinds[spec.name] = Kind(Codec.RAW, DType.FLOAT32, spec.shape)
    if features is None:
        kinds["record"] = Kind(Codec.OPAQUE)
    return place.done(
        M.write_indexed(
            dataset_uri,
            blobs,
            scalars,
            [M.object_name(u) for u in uris],
            "forebay.index.tfrecord",
            out,
            endpoint,
            kinds,
        )
    )


def index_lines(
    manifest_dir: str | os.PathLike[str],
    file_paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    fields: Sequence[str] | None = None,
    root_dir: str | os.PathLike[str] | None = None,
    endpoint: str | None = None,
    skip_header: bool = False,
    overwrite: bool = False,
) -> Indexed:
    """Index text or JSONL files in place, with one row per line.

    Each line becomes a `line` blob, read in place without a copy. For JSONL files, the keys in
    `fields` are parsed from each line into scalar columns, which plans can filter and weight on.
    Blank lines are skipped. The files must be uncompressed text.

    Args:
        manifest_dir: Where to write the manifest: a directory, or an `s3://` prefix.
        file_paths: A glob, or a list of text files, in the store of `root_dir`. Relative ones
            start from `root_dir`, or from the working directory without it.
        fields: The JSON keys to store as scalar columns. `None` parses nothing.
        root_dir: Where relative paths and patterns start: a directory, or an `s3://` or
            `http(s)://` prefix. Absolute paths and URLs ignore it. `None` starts from the working
            directory. All files must be in its store, or in that of `manifest_dir` with `None`.
        endpoint: The object-store endpoint for `s3://` paths.
        skip_header: Skip the first line of each file.
        overwrite: Replace a dataset that `forebay.ingest`, `forebay.writer` or `forebay.prime`
            wrote at `manifest_dir`, and delete those of its files that the new manifest does not
            name. An indexed dataset gets a new version without it.

    Returns:
        An `Indexed`: the indexed data as `.dataset`, ready for `forebay.Plan`, and the manifest
        version written as `.manifest_path`.

    Raises:
        FileExistsError: `manifest_dir` holds a dataset with files of its own, and `overwrite` is
            false.
        ValueError: No files match `file_paths`, or a file is compressed or is not text."""
    from forebay.index._files import _paths

    dataset_uri, out = written_to(manifest_dir, root_dir)
    place = Reindex("forebay.index.lines", manifest_dir, overwrite, endpoint)
    resolve = resolver(manifest_dir, root_dir)
    uris = _paths("forebay.index.lines", file_paths, resolve, endpoint, manifest_dir)
    M.check_same_store(dataset_uri, uris)
    blobs: dict[str, tuple[list[int], list[int], list[int]]] = {"line": ([], [], [])}
    scalars: dict[str, list[Any]] = {"source": [], **{c: [] for c in (fields or [])}}
    # The keys that any line has.
    seen: dict[str, None] = {}
    for oi, u in enumerate(uris):
        with M.open_ranged(u, endpoint) as f:
            head = f.read(1 << 16)
            f.seek(0)
            if what := not_text(head):
                raise ValueError(
                    f"{u}: {what}, not lines of text"
                    + (
                        ", so its lines cannot be read by range. Decompress it. "
                        "forebay.ingest.tokenize reads .jsonl.gz files as they are"
                        if what in COMPRESSED.values()
                        else ""
                    )
                )
            pos, k = 0, 0
            for raw in f:
                ln = len(raw)
                body = raw.rstrip(b"\r\n")
                if (skip_header and k == 0) or not body.strip():
                    pos += ln
                    k += 1
                    continue
                for x, v in zip(blobs["line"], (oi, pos, len(body))):
                    x.append(v)
                scalars["source"].append(f"{u}:{k}")
                if fields:
                    obj = json_object(body, u, k + 1)
                    seen.update(dict.fromkeys(obj))
                    for c in fields:
                        scalars[c].append(obj.get(c))
                pos += ln
                k += 1
    if scalars["source"]:
        check_names("forebay.index.lines(fields=)", fields or (), seen, "any line")
    from forebay.kinds import Kind
    from forebay.options import Codec

    return place.done(
        M.write_indexed(
            dataset_uri,
            blobs,
            scalars,
            [M.object_name(u) for u in uris],
            "forebay.index.lines",
            out,
            endpoint,
            {"line": Kind(Codec.UTF8)},
        )
    )
