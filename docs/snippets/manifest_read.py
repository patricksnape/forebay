import os

import pyarrow.feather as feather

import forebay

# The manifest of the two WebDataset shards that snippets/ingest_shards.py indexes in place: its current version.
manifest = forebay.Dataset("data/ing_shards").manifest_dir()
rows = feather.read_table(f"{manifest}/rows.arrow")
objects = feather.read_table(f"{manifest}/objects.arrow")
print(rows.schema)
print(rows.num_rows, "rows;", objects.num_rows, "objects")

# A sample's bytes are the range [offset, offset + len) of its object, so one ranged read gets them.
r = rows.slice(3, 1).to_pylist()[0]
# Object paths are relative to the store root.
path = os.path.join(os.sep, objects["path"][r["image.object"]].as_py())
with open(path, "rb") as f:
    f.seek(r["image.offset"])
    jpeg = f.read(r["image.len"])
print(r, "->", os.path.basename(path), len(jpeg), "bytes, JPEG:", jpeg[:2] == b"\xff\xd8")
# Which columns are blobs and how they decode: columns.arrow, one row per column.
print(
    feather.read_table(f"{manifest}/columns.arrow")
    .select(["name", "role", "codec", "kind_role"])
    .to_pylist()
)
