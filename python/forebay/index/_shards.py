r"""Index WebDataset-style tar shards (and STORED zip archives) as a forebay dataset, zero copy.

Shards may be local, on s3:// (listed by pattern) or http(s):// (pass the shard list);
indexing reads only headers, with ranged reads.

    forebay.index.shards(MANIFEST_DIR, SHARDS_DIR, pattern="*.tar")

Every shard under SHARDS_DIR matching `pattern` (recursive) is scanned once for its members' byte
ranges; members group into samples by key within their shard (the member path up to the first '.' of
its file name: `dir/abc.jpg` and `dir/abc.cls` are sample `dir/abc`); the same key in two shards is
two samples. The manifest (MANIFEST_DIR/_forebay) points straight into the
shards, so any source reads them with ranged reads (local, s3:// or http(s):// once SHARDS_DIR is
uploaded or served as is; the object paths are rebased onto the dataset's directory):
- image members (`image_ext=`, by default jpg, jpeg, png and webp) -> blob column `image`
  (`forebay.Image`'s), other binary members -> a blob column per extension (e.g. `npy`,
  `seg.png`), readable by forebay.Bytes / forebay.Python / forebay.Tensor;
- `.cls` -> integer scalar column `label`; `.txt`, `.json` and other small text members
  (`text_ext=`) -> string scalar columns named by extension; `key` = the sample key,
  `shard` = its shard and `source` = `<shard>#<key>`, unique across the dataset.
Zip members stored uncompressed are byte ranges (zero copy). Deflated members (zip's default) get a
virtual object (`<zip>#deflate@<offset>+<length>`): sources inflate them on read (forebay_io
InflateTransport), so they cost one inflate per read instead of none; `zip -0` avoids it. Other
compression methods (bzip2, lzma) are refused.
"""

from __future__ import annotations

import os
import pathlib
import struct
import tarfile
import zipfile
from collections.abc import Callable, Collection, Iterator, Sequence
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from forebay import _manifest as M
from forebay._inputs import reading
from forebay._indexed import Indexed, written_to
from forebay._output import Reindex
from forebay.index._template import Template
from forebay._paths import location, path_str

if TYPE_CHECKING:
    from forebay.kinds import Kind

IMAGE_EXT = ("jpg", "jpeg", "png", "webp")
TEXT_EXT = ("cls", "txt", "json", "caption", "id")


def _split(name: str) -> tuple[str, str]:
    d, f = os.path.split(name)
    if "." not in f:
        return name, ""
    base, ext = f.split(".", 1)
    return (f"{d}/{base}" if d else base), ext.lower()


def _tar_members(
    f: IO[bytes], name: str, keep: Callable[[str], bool] | None = None
) -> Iterator[tuple[str, int, int, bytes | None]]:
    """The regular members of the tar file `name` (seekable file object).

    Yields (member name, data offset, size, payload); payload: the bytes of members `keep(name)`
    selects (read while scanning, where they sit right after their header: no second pass over the
    shard), else None.

    Raises:
        ValueError: The file is not a tar file, or was cut short."""
    size = f.seek(0, os.SEEK_END)
    f.seek(0)
    with reading(name, "an uncompressed tar file"), tarfile.open(fileobj=f, mode="r:") as t:
        for m in t:
            if m.isfile():
                if m.offset_data + m.size > size:
                    raise ValueError(f"it was cut short, inside its member {m.name!r}")
                data = None
                if keep is not None and keep(m.name):
                    member = t.extractfile(m)
                    # m is a regular file.
                    assert member is not None
                    data = member.read()
                yield m.name, m.offset_data, m.size, data
        # tarfile takes a bad header after the first member for the end. The end is zeros, or none.
        f.seek(t.offset)
        head = f.read(tarfile.BLOCKSIZE)
        if head and (len(head) < tarfile.BLOCKSIZE or head.strip(b"\0")):
            raise ValueError(f"no member starts at byte {t.offset}, where the last one ends")


def _zip_members(f: IO[bytes], name: str) -> Iterator[tuple[str, int, int, int | None]]:
    """(member name, data offset, size, compressed size or None) of a zip's members.

    Stored ones
    (None) are plain byte ranges, deflated ones the compressed range (inflated on read); other
    methods raise. The central directory comes from the end of the file, each member's data offset
    from its local header (whose extra field may differ from the central one)."""
    with reading(name, "a zip file"):
        z = zipfile.ZipFile(f)
    bad = [
        i.filename
        for i in z.infolist()
        if not i.is_dir() and i.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
    ]
    if bad:
        raise ValueError(
            f"{name}: {len(bad)} members compressed with another method than deflate "
            f"(e.g. {bad[0]!r}); store them (zip -0) or deflate them"
        )
    for i in sorted((i for i in z.infolist() if not i.is_dir()), key=lambda i: i.header_offset):
        f.seek(i.header_offset)
        h = f.read(30)
        if h[:4] != b"PK\x03\x04":
            raise ValueError(f"{name}: bad local header for {i.filename!r}")
        n, x = struct.unpack("<HH", h[26:30])
        packed = i.compress_size if i.compress_type == zipfile.ZIP_DEFLATED else None
        yield i.filename, i.header_offset + 30 + n + x, i.file_size, packed


def _shards(
    root: str, pattern: str, shards: Sequence[str] | None, endpoint: str | None
) -> list[str]:
    if shards is not None:
        return [s if "://" in s or os.path.isabs(s) else root.rstrip("/") + "/" + s for s in shards]
    scheme = M.split(root)[0]
    if scheme == "file":
        r = M.split(root)[2]
        return sorted(
            str(p) for p in Path(r).rglob(pattern) if p.is_file() and "_forebay" not in p.parts
        )
    if scheme in ("http", "https"):
        raise ValueError(
            "an http(s) shards_dir cannot be listed: pass shard_paths=[...] (paths or URLs)"
        )
    return [
        u
        for u, _ in M.list_files(root.rstrip("/") + "/**/" + pattern, endpoint)
        if "/_forebay/" not in u
    ]


def index_shards(
    manifest_dir: str | os.PathLike[str],
    shards_dir: str | os.PathLike[str],
    *,
    pattern: str = "*.tar",
    image_ext: Collection[str] = IMAGE_EXT,
    text_ext: Collection[str] = TEXT_EXT,
    shard_paths: Sequence[str | os.PathLike[str]] | None = None,
    endpoint: str | None = None,
    key: Template | None = None,
    overwrite: bool = False,
) -> Indexed:
    """Index WebDataset shards in place: `.tar` or `.zip` files, with one row per sample.

    ```python
    indexed = forebay.index.shards("data/ds", "data/shards")
    plan = forebay.Plan(indexed.dataset, global_batch_size=256)
    ```

    Files of one shard that share a name up to the first dot are one sample. Its image becomes the
    `image` column, its texts become columns named after their extensions, and every other file a
    column of bytes. Only headers and texts are read, by range.

    Args:
        manifest_dir: Where to write the manifest: a directory, or an `s3://` prefix. `shards_dir`
            itself puts it beside the shards, so that `forebay.Dataset(shards_dir)` opens it.
        shards_dir: The directory, `s3://` or `http(s)://` prefix that the shards are in.
        pattern: The names of the shards to index, below `shards_dir`.
        image_ext: The extensions read as the `image` column, whichever a sample has. A sample with
            two of them, such as an image and a PNG mask, is an error: pass the image's alone, and
            the others become columns of their own.
        text_ext: The extensions stored as text columns.
        shard_paths: The shards, as paths or URLs, in place of `pattern`. Relative ones start from
            `shards_dir`. Needed over `http(s)://`, which cannot be listed.
        endpoint: The URL of an S3-compatible service. `None` uses AWS.
        key: A [`Template`][forebay.index.Template] that reads more columns from each sample's key,
            such as `"{split}/{id}"`.
        overwrite: Replace a dataset that `forebay.ingest`, `forebay.writer` or `forebay.prime`
            wrote at `manifest_dir`, and delete those of its files that the new manifest does not
            name. An indexed dataset gets a new version without it.

    Returns:
        An `Indexed`: the indexed data as `.dataset`, ready for `forebay.Plan`, and the manifest
        version written as `.manifest_path`.

    Raises:
        FileExistsError: `manifest_dir` holds a dataset with files of its own, and `overwrite` is
            false.
        ValueError: No shards match, a sample holds several images, or a `.zip` member is compressed
            with another method than deflate."""
    shards_dir = path_str(shards_dir)
    root = location(shards_dir)
    out = written_to(manifest_dir, shards_dir)[1]
    place = Reindex("forebay.index.shards", manifest_dir, overwrite, endpoint)
    given = None if shard_paths is None else [path_str(p) for p in shard_paths]
    uris = _shards(root, pattern, given, endpoint)
    if not uris:
        raise ValueError(f"no shards matching {pattern!r} under {root}")
    M.check_same_store(root, uris)
    # A sample is (shard, key): keys are a shard's own (WebDataset repeats them across shards).
    Sample = tuple[int, str]
    # (shard, key) -> {ext: (object, offset, size)}.
    samples: dict[Sample, dict[str, tuple[int, int, int]]] = {}
    order: list[Sample] = []
    # (shard, key) -> {ext: str}.
    texts: dict[Sample, dict[str, str]] = {}
    objects = [M.object_name(u) for u in uris]
    for oi, u in enumerate(uris):
        with M.open_ranged(u, endpoint) as f:
            members: list[tuple[str, int, int, int | None, bytes | None]]
            if u.endswith(".zip"):
                members = [(n, o, s, p, None) for n, o, s, p in _zip_members(f, u)]
            else:
                members = [
                    (n, o, s, None, d)
                    for n, o, s, d in _tar_members(f, u, lambda n: _split(n)[1] in text_ext)
                ]
            need_text: list[tuple[Sample, str, int, int, int | None]] = []
            for name, off, size, packed, payload in members:
                k, ext = _split(name)
                if not ext:
                    continue
                sk = (oi, k)
                if sk not in samples:
                    samples[sk] = {}
                    order.append(sk)
                if ext in text_ext and payload is not None:
                    texts.setdefault(sk, {})[ext] = payload.decode("utf-8", "replace").strip()
                elif ext in text_ext:
                    need_text.append((sk, ext, off, size, packed))
                elif packed is None:
                    samples[sk][ext] = (oi, off, size)
                else:
                    # Deflated: a virtual object of its own, read from 0 (inflated).
                    objects.append(M.deflated_name(objects[oi], off, packed))
                    samples[sk][ext] = (len(objects) - 1, 0, size)
            for sk, ext, off, size, packed in need_text:
                f.seek(off)
                raw = f.read(size if packed is None else packed)
                if packed is not None:
                    import zlib

                    raw = zlib.decompress(raw, -15)
                texts.setdefault(sk, {})[ext] = raw.decode("utf-8", "replace").strip()
    blob_ext = sorted({e for k in order for e in samples[k]})
    col = {e: ("image" if e in image_ext else e) for e in blob_ext}
    # The `image` column takes whichever image extension a sample has. A sample with two is two
    # fields (an image and its mask, say), not a choice: the user names the image one.
    both = [(k, sorted(e for e in samples[sk] if e in image_ext)) for sk in order for k in (sk[1],)]
    both = [(k, es) for k, es in both if len(es) > 1]
    if both:
        k, es = both[0]
        raise ValueError(
            f"forebay.index.shards: {len(both)} sample(s) hold several image extensions, so the "
            f"one 'image' column cannot choose; e.g. sample {k!r} has {es}. Pass "
            f"image_ext=({es[0]!r},) (the image; the others become columns of their own, as "
            f"{es[1]!r})"
        )
    blobs: dict[str, tuple[list[int], list[int], list[int]]] = {}
    for n in sorted(set(col.values())):
        exts = [e for e in blob_ext if col[e] == n]
        loc = [next((samples[k][e] for e in exts if e in samples[k]), (0, 0, 0)) for k in order]
        blobs[n] = ([x[0] for x in loc], [x[1] for x in loc], [x[2] for x in loc])
    scalars: dict[str, list[Any]] = {
        "source": [f"{uris[oi]}#{k}" for oi, k in order],
        "key": [k for _, k in order],
        "shard": [uris[oi] for oi, _ in order],
    }
    for e in sorted({e for k in texts for e in texts[k]}):
        vals = [texts.get(k, {}).get(e) for k in order]
        if e == "cls":
            scalars["label"] = [int(v) if v not in (None, "") else -1 for v in vals]
        else:
            scalars[e] = vals
    categories: M.Categories = ()
    if key is not None:
        fields, categories = key.columns([k for _, k in order], "", keys=True)
        for k, v in fields.items():
            if k in scalars:
                raise ValueError(f"key: its field {k!r} is already a column of the shards' samples")
            scalars[k] = v
    from forebay.kinds import infer

    kinds: dict[str, Kind] = {n: infer(next(e for e in blob_ext if col[e] == n)) for n in blobs}
    return place.done(
        M.write_indexed(
            root if "://" in root else os.path.abspath(root),
            blobs,
            scalars,
            objects,
            "forebay.index.shards",
            out,
            endpoint,
            kinds,
            categories=categories,
        )
    )
