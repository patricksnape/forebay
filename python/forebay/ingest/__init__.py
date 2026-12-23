"""Write a new dataset from data you already have, copying it into forebay's media files.

The rule between the two modules: [`forebay.index`](#forebay.index) leaves the data where it is and
writes a manifest, and `forebay.ingest` writes a new dataset. Ingest when the files are many small
objects on an object store, because one large object is read with far fewer requests. Ingest too
when the format cannot be read in place, or to encode the data again on the way.

```python
written = forebay.ingest.video("data/ds", "data/videos", gop=0.5)
plan = forebay.Plan(written.dataset, global_batch_size=8)
```

Choose the function by what the data is:

- image files, in one folder per class: [`forebay.ingest.images`][forebay.ingest.images]
- video and audio files: [`forebay.ingest.video`][forebay.ingest.video]
- `.safetensors` files: [`forebay.ingest.tensors`][forebay.ingest.tensors]
- Parquet files with media in them: [`forebay.ingest.parquet`][forebay.ingest.parquet]
- 3D images with label maps: [`forebay.ingest.volumes`][forebay.ingest.volumes]
- text to tokenize, plain, as chats or as preference pairs:
  [`forebay.ingest.tokenize`][forebay.ingest.tokenize]
- any Python dataset or loader: [`forebay.ingest.from_loader`][forebay.ingest.from_loader]

[`forebay.writer`](#forebay.writer) writes any other data from Python. See
[Getting data in](../guides/ingest.md).
"""

from __future__ import annotations

from forebay.ingest._from_loader import from_loader
from forebay.ingest._images import images
from forebay.ingest._parquet import parquet
from forebay.ingest._tensors import tensors
from forebay.ingest._tokenize import Chat, Preference, tokenize
from forebay.ingest._video import video
from forebay.ingest._volumes import msd_cases, volumes

__all__ = [
    "images",
    "video",
    "tensors",
    "parquet",
    "volumes",
    "msd_cases",
    "tokenize",
    "Chat",
    "Preference",
    "from_loader",
]
