import os
import zipfile

import pyarrow as pa
import pyarrow.ipc as ipc

import forebay

# The manifest of the two WebDataset shards that snippets/ingest_shards.py
# indexes in place: its current version, one file (a ZIP of Arrow tables).
manifest = zipfile.ZipFile(forebay.Dataset("data/ing_shards").manifest_path())
print(manifest.namelist())


def table(name: str) -> pa.Table:
    return ipc.open_file(pa.py_buffer(manifest.read(name))).read_all()


rows, objects = table("rows.arrow"), table("objects.arrow")
print(rows.schema)
print(rows.num_rows, "rows;", objects.num_rows, "objects")

# A sample's bytes are the range [offset, offset + len) of its object, so one
# ranged read gets them.
cols = ["image_object", "image_offset", "image_len", "label"]
r = rows.select(cols).slice(3, 1).to_pylist()[0]
# Object paths are relative to the store root.
path = os.path.join(os.sep, objects["path"][r["image_object"]].as_py())
with open(path, "rb") as f:
    f.seek(r["image_offset"])
    jpeg = f.read(r["image_len"])
is_jpeg = jpeg[:2] == b"\xff\xd8"
assert is_jpeg
print(r, "->", os.path.basename(path), len(jpeg), "bytes, JPEG:", is_jpeg)
# Which columns are blobs and how they decode: columns.arrow, one row per
# column.
print(table("columns.arrow").select(["name", "role", "codec"]).to_pylist())
