"""Make a dataset from data you already have, without copying it.

The rule between the two modules: `forebay.index` leaves the data where it is and writes a manifest,
and [`forebay.ingest`](#forebay.ingest) writes a new dataset. Indexing records where each sample is
stored, as a file or a range of bytes in one, together with its labels and metadata. The files stay
where they are: on a local disk, on S3 or behind HTTP.

```python
# Images, with one folder per class.
indexed = forebay.index.files(
    "data/ds", "data/images/**/*.jpg", fields_from_path=forebay.index.IMAGE_FOLDER
)
plan = forebay.Plan(indexed.dataset, global_batch_size=256)
```

Choose the function by how the data is stored:

- one file per sample: [`forebay.index.files`][forebay.index.files]
- several files per sample, parts of files, or labels in a table:
  [`forebay.index.table`][forebay.index.table]
- WebDataset tar shards: [`forebay.index.shards`][forebay.index.shards]
- a Lance dataset: [`forebay.index.lance`][forebay.index.lance]
- TFRecord files: [`forebay.index.tfrecord`][forebay.index.tfrecord]
- JSONL or text files, one sample per line: [`forebay.index.lines`][forebay.index.lines]
- tokenized text (Megatron, NumPy, datatrove): [`forebay.index.tokens`][forebay.index.tokens]
- text to tokenize: [`forebay.index.tokenize`][forebay.index.tokenize]
- a Zarr v3 array: [`forebay.index.zarr`][forebay.index.zarr]
- any Python dataset or loader (this one writes a copy):
  [`forebay.index.from_loader`][forebay.index.from_loader]
- several datasets you have indexed, joined into one: [`forebay.index.union`][forebay.index.union]

See [Getting data in](../guides/ingest.md). Some of these also run from the command line, such as
`python -m forebay.index._files`.
"""

from __future__ import annotations

from forebay._indexed import Indexed
from forebay.index._template import IMAGE_FOLDER, PARENT, Template
from forebay.index._files import File
from forebay.index._files import index_files as files
from forebay.index._files import index_table as table
from forebay.index._lance import index_lance as lance
from forebay.index._records import Bytes, Float, FloatList, Int, Str
from forebay.index._records import index_lines as lines
from forebay.index._records import index_tfrecord as tfrecord
from forebay.index._shards import index_shards as shards
from forebay.index._tokens import TokenFormat
from forebay.index._tokens import index_tokens as tokens
from forebay.index._from_loader import from_loader
from forebay.index._tokenize import Chat, Preference, tokenize
from forebay.index._union import union
from forebay.index._zarr import index_zarr as zarr

__all__ = [
    "Indexed",
    "files",
    "table",
    "File",
    "Template",
    "IMAGE_FOLDER",
    "PARENT",
    "shards",
    "lance",
    "tfrecord",
    "lines",
    "tokens",
    "tokenize",
    "Chat",
    "Preference",
    "from_loader",
    "TokenFormat",
    "Bytes",
    "Str",
    "Int",
    "Float",
    "FloatList",
    "zarr",
    "union",
]
