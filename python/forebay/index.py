"""Getting data in: index data where it is.

Indexing writes a forebay manifest (`<dataset>/_forebay/`) that records, for every sample, which object holds
its bytes and at which byte range, plus its labels and metadata. It reads no pixels and copies nothing: the
files, shards or records stay where they are (a local directory, `s3://` or `http(s)://`), and every later
read of a sample is one ranged read. `fb.Dataset(uri)` then opens the dataset.

```python
import forebay as fb

fb.index.files("data/ds", "data/images/**/*.jpg", path=fb.index.IMAGE_FOLDER)  # an ImageFolder tree
fb.index.files("data/ds", "data/raw/**/*.jpg",
               path=fb.index.Template("{class}/{session}/{frame:d}.jpg", label="class"))  # fields from paths
fb.index.table("data/ds", rows, files={"image": fb.index.File()})    # a table of paths and labels
fb.index.shards("s3://bucket/wds")                                   # WebDataset tar shards
fb.index.tfrecord("data/ds", "data/*.tfrecord", features={"image": fb.index.Bytes("image"),
                                                           "label": fb.index.Int("label")})
fb.index.lines("data/caps", "data/*.jsonl", fields=["caption"])     # JSONL or text, one row per line
fb.index.tokens("data/web", "data/web/*.bin")                       # tokenized corpora (Megatron, .npy, datatrove)
fb.index.zarr("data/w", "data/era5.zarr", "t2m", fb.Window(dims={"time": 24}))  # windows of a Zarr v3 array
```

Each is also a command (`python -m forebay.tools.index_files`, `index_shards`, `index_records`, `index_tokens`).
"""
from __future__ import annotations

from forebay.tools._indexed import Indexed
from forebay.tools._template import IMAGE_FOLDER, PARENT, Template
from forebay.tools.index_files import File
from forebay.tools.index_files import index_files as files
from forebay.tools.index_files import index_table as table
from forebay.tools.index_records import Bytes, Float, FloatList, Int, Str
from forebay.tools.index_records import index_lines as lines
from forebay.tools.index_records import index_tfrecord as tfrecord
from forebay.tools.index_shards import index as shards
from forebay.tools.index_tokens import TokenFormat
from forebay.tools.index_tokens import index_tokens as tokens
from forebay.tools.from_loader import from_loader
from forebay.tools.tokenize_corpus import Chat, Preference, tokenize
from forebay.windows import index_zarr as zarr

__all__ = ["Indexed", "files", "table", "File", "Template", "IMAGE_FOLDER", "PARENT", "shards", "tfrecord", "lines", "tokens", "tokenize", "Chat", "Preference", "from_loader", "TokenFormat", "Bytes", "Str", "Int", "Float", "FloatList", "zarr"]
