"""Build a forebay image dataset from an ImageFolder tree (one directory per class).

    python -m forebay.tools.ingest_images DATASET_DIR IMAGES_DIR [--seed 0] [--endpoint URL]

Each row keeps the original JPEG bytes verbatim in the media files (`image`; never one object per image) plus
`label` (class index, sorted directory names), `width`, `height` and `source`; the manifest is written with
them (`forebay.writer`). Rows are written in a seeded random order (as shard converters do) so runs of adjacent
rows mix classes; pass --seed -1 to keep directory order. To read the images where they are instead, index
them: `forebay.index.files`.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import random
import struct
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np


def jpeg_size(b: bytes) -> tuple[int, int]:
    """(width, height) from a JPEG's SOF marker (0, 0 if not found)."""
    i = 2
    while i + 9 < len(b):
        if b[i] != 0xFF:
            i += 1
            continue
        m = b[i + 1]
        if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            h, w = struct.unpack(">HH", b[i + 5 : i + 9])
            return w, h
        if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
            i += 2
            continue
        i += 2 + struct.unpack(">H", b[i + 2 : i + 4])[0]
    return 0, 0


def schema() -> dict[str, Any]:
    """The dataset's columns (`forebay.writer` types)."""
    from forebay import writer

    return {
        "id": np.int64,
        "source": str,
        "image": writer.Blob(),
        "label": np.int32,
        "width": np.int32,
        "height": np.int32,
    }


def batches(items: Sequence[tuple[int, str, int]], rows: int = 1024) -> Iterator[dict[str, Any]]:
    """The rows of `items` ((id, path, label)) in batches of `rows`, with each image's bytes and size."""
    for s in range(0, len(items), rows):
        chunk = items[s : s + rows]
        data = [pathlib.Path(p).read_bytes() for _, p, _ in chunk]
        wh = [jpeg_size(d) for d in data]
        yield {
            "id": [i for i, _, _ in chunk],
            "source": [p for _, p, _ in chunk],
            "image": data,
            "label": [y for _, _, y in chunk],
            "width": [w for w, _ in wh],
            "height": [h for _, h in wh],
        }


def main(argv: Sequence[str] | None = None) -> None:
    """Run the command.

    Args:
        argv: Arguments; `None`: the process's."""
    from forebay import writer

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("dataset_dir")
    ap.add_argument("images_dir")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--endpoint", default=None, help="object-store endpoint for an s3:// DATASET_DIR"
    )
    a = ap.parse_args(argv)
    classes = sorted(
        d for d in os.listdir(a.images_dir) if os.path.isdir(os.path.join(a.images_dir, d))
    )
    files = [
        (os.path.join(a.images_dir, c, f), y)
        for y, c in enumerate(classes)
        for f in sorted(os.listdir(os.path.join(a.images_dir, c)))
    ]
    if a.seed >= 0:
        random.Random(a.seed).shuffle(files)
    items = [(i, p, y) for i, (p, y) in enumerate(files)]
    writer.write(
        a.dataset_dir,
        schema(),
        batches(items),
        endpoint=a.endpoint,
        overwrite=True,
        builder="forebay.tools.ingest_images",
    )
    print(f"{len(items)} images, {len(classes)} classes -> {a.dataset_dir}")


if __name__ == "__main__":
    main()
