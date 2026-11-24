"""Index WebDataset-style tar shards (and STORED zip archives) as a forebay dataset, zero copy.

    python -m forebay.tools.index_shards ROOT [--pattern '*.tar'] [--image-ext jpg,jpeg,png,webp]
    forebay.tools.index_shards.index(ROOT, pattern="*.tar")

Every shard under ROOT matching `pattern` (recursive) is scanned once for its members' byte ranges;
members group into samples by key (the member path up to the first '.' of its file name:
`dir/abc.jpg` and `dir/abc.cls` are sample `dir/abc`). The manifest (ROOT/_forebay) points straight
into the shards, so any lane reads them with ranged reads (local, s3:// or http(s):// once ROOT is
uploaded or served as is; the object paths are rebased onto the dataset URI):
- image members (--image-ext) -> blob column `image` (the image lane's), other binary members ->
  a blob column per extension (e.g. `npy`, `seg.png`), readable by .python(columns=...) / tensors;
- `.cls` -> integer scalar column `label`; `.txt`, `.json` and other small text members
  (--text-ext) -> string scalar columns named by extension; `source` = the sample key.
Zip archives must store members uncompressed (ZIP_STORED): deflated members cannot be ranged reads.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import tarfile
import zipfile
from pathlib import Path

IMAGE_EXT = ("jpg", "jpeg", "png", "webp")
TEXT_EXT = ("cls", "txt", "json", "caption", "id")


def _split(name: str) -> tuple[str, str]:
    d, f = os.path.split(name)
    if "." not in f:
        return name, ""
    base, ext = f.split(".", 1)
    return (f"{d}/{base}" if d else base), ext.lower()


def _tar_members(path: str):
    """(member name, data offset, size) of a tar file's regular members."""
    with tarfile.open(path, "r:") as t:
        for m in t:
            if m.isfile():
                yield m.name, m.offset_data, m.size


def _zip_members(path: str):
    """(member name, data offset, size) of a zip's STORED members (raises on compressed ones)."""
    with zipfile.ZipFile(path) as z, open(path, "rb") as f:
        bad = [i.filename for i in z.infolist() if not i.is_dir() and i.compress_type != zipfile.ZIP_STORED]
        if bad:
            raise ValueError(f"{path}: {len(bad)} compressed members (e.g. {bad[0]!r}); forebay reads byte "
                             f"ranges, so zip shards must store members uncompressed (zip -0)")
        for i in z.infolist():
            if i.is_dir():
                continue
            f.seek(i.header_offset)
            h = f.read(30)
            if h[:4] != b"PK\x03\x04":
                raise ValueError(f"{path}: bad local header for {i.filename!r}")
            n, x = struct.unpack("<HH", h[26:30])
            yield i.filename, i.header_offset + 30 + n + x, i.file_size


def _store_root(uri: str) -> str:
    """forebay_manifest::store_root: the store-relative path objects are named under."""
    if "://" in uri:
        scheme, rest = uri.split("://", 1)
        p = rest if scheme == "file" else (rest.split("/", 1)[1] if "/" in rest else "")
    else:
        p = uri
    return p.strip("/")


def index(root: str, pattern: str = "*.tar", image_ext=IMAGE_EXT, text_ext=TEXT_EXT, out: str | None = None) -> str:
    """Scan ROOT's shards and write the manifest (default ROOT/_forebay). Returns its directory."""
    import pyarrow as pa
    import pyarrow.ipc as ipc

    root = os.path.abspath(root)
    shards = sorted(str(p) for p in Path(root).rglob(pattern) if p.is_file() and "_forebay" not in p.parts)
    if not shards:
        raise ValueError(f"no shards matching {pattern!r} under {root}")
    base = _store_root(root)
    objects = [f"{base}/{os.path.relpath(s, root)}".lstrip("/") for s in shards]
    samples: dict = {}  # key -> {ext: (object, offset, size)}
    order: list = []
    texts: dict = {}  # key -> {ext: str}
    for oi, s in enumerate(shards):
        members = _zip_members(s) if s.endswith(".zip") else _tar_members(s)
        need_text = []
        for name, off, size in members:
            key, ext = _split(name)
            if not ext:
                continue
            if key not in samples:
                samples[key] = {}
                order.append(key)
            if ext in text_ext:
                need_text.append((key, ext, off, size))
            else:
                samples[key][ext] = (oi, off, size)
        if need_text:
            with open(s, "rb") as f:
                for key, ext, off, size in need_text:
                    f.seek(off)
                    texts.setdefault(key, {})[ext] = f.read(size).decode("utf-8", "replace").strip()
    blob_ext = sorted({e for k in order for e in samples[k]})
    col = {e: ("image" if e in image_ext else e) for e in blob_ext}
    # Several image extensions (jpg and png): the one `image` column takes whichever a sample has.
    names = sorted(set(col.values()))
    arrays, fields = [], []
    for n in names:
        exts = [e for e in blob_ext if col[e] == n]
        loc = [next((samples[k][e] for e in exts if e in samples[k]), (0, 0, 0)) for k in order]
        for suffix, typ, i in ((".object", pa.uint32(), 0), (".offset", pa.uint64(), 1), (".len", pa.uint32(), 2)):
            fields.append(pa.field(n + suffix, typ, nullable=False))
            arrays.append(pa.array([x[i] for x in loc], typ))
    scalars = ["source"]
    fields.append(pa.field("source", pa.string(), nullable=False))
    arrays.append(pa.array(order, pa.string()))
    text_cols = sorted({e for k in texts for e in texts[k]})
    for e in text_cols:
        vals = [texts.get(k, {}).get(e) for k in order]
        if e == "cls":
            fields.append(pa.field("label", pa.int64()))
            arrays.append(pa.array([int(v) if v not in (None, "") else -1 for v in vals], pa.int64()))
            scalars.append("label")
        else:
            fields.append(pa.field(e, pa.string()))
            arrays.append(pa.array(vals, pa.string()))
            scalars.append(e)
    out = out or os.path.join(root, "_forebay")
    os.makedirs(out, exist_ok=True)
    tbl = pa.Table.from_arrays(arrays, schema=pa.schema(fields))
    with ipc.new_file(os.path.join(out, "rows.arrow"), tbl.schema) as w:
        for b in tbl.to_batches(max_chunksize=65536):
            w.write_batch(b)
    osch = pa.schema([pa.field("path", pa.string(), False)])
    with ipc.new_file(os.path.join(out, "objects.arrow"), osch) as w:
        w.write_table(pa.table({"path": pa.array(objects, pa.string())}, schema=osch))
    fs = pa.schema([pa.field(n, pa.uint64(), False) for n in ("fragment_id", "first_row", "rows")])
    with ipc.new_file(os.path.join(out, "fragments.arrow"), fs) as w:
        w.write_table(pa.table({"fragment_id": pa.array([0], pa.uint64()), "first_row": pa.array([0], pa.uint64()),
                                "rows": pa.array([len(order)], pa.uint64())}, schema=fs))
    meta = {"format_version": 1, "dataset_uri": root, "dataset_version": 0, "blob_columns": names,
            "scalar_columns": scalars, "rows": len(order), "builder": "forebay.tools.index_shards"}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--pattern", default="*.tar")
    ap.add_argument("--image-ext", default=",".join(IMAGE_EXT))
    ap.add_argument("--text-ext", default=",".join(TEXT_EXT))
    a = ap.parse_args(argv)
    out = index(a.root, a.pattern, tuple(a.image_ext.split(",")), tuple(a.text_ext.split(",")))
    print(f"manifest: {out}")


if __name__ == "__main__":
    main()
