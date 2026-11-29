import json
import os

import pyarrow.feather as feather

# The manifest of the two WebDataset shards indexed in place (snippets/ingest_shards.py).
manifest = "data/ing_shards/_forebay"
rows = feather.read_table(f"{manifest}/rows.arrow")
objects = feather.read_table(f"{manifest}/objects.arrow")
print(rows.schema)
print(rows.num_rows, "rows;", objects.num_rows, "objects")

# A sample's bytes: its object, then [offset, offset + len) of it. One ranged read.
r = rows.slice(3, 1).to_pylist()[0]
path = os.path.join(os.sep, objects["path"][r["image.object"]].as_py())   # (relative to the store root)
with open(path, "rb") as f:
    f.seek(r["image.offset"])
    jpeg = f.read(r["image.len"])
print(r, "->", os.path.basename(path), len(jpeg), "bytes, JPEG:", jpeg[:2] == b"\xff\xd8")
print(json.load(open(f"{manifest}/meta.json"))["kinds"])
