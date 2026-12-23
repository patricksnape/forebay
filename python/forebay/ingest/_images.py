"""`forebay.ingest.images`: an ImageFolder tree as one dataset of packed images."""

from __future__ import annotations

import os
import pathlib
import struct
from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np

from forebay._indexed import Indexed
from forebay._output import check_output, is_written, swapped
from forebay._paths import path_str
from forebay.ingest._common import Progress, shuffled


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
    """The rows of `items` (id, path, label) in batches of `rows`, with image bytes and sizes."""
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


def images(
    dataset_dir: str | os.PathLike[str],
    images_dir: str | os.PathLike[str],
    *,
    seed: int | None = 0,
    endpoint: str | None = None,
    overwrite: bool = False,
) -> Indexed:
    """Write a dataset from an ImageFolder tree: one directory per class, holding its images.

    Each row has the image file's bytes, unchanged, as the column `image`, with `label` (the
    class's position in the sorted directory names), `width`, `height` and `source`, the file's
    path. To read the images where they are
    instead, use [`forebay.index.files`][forebay.index.files].

    ```python
    written = forebay.ingest.images("data/ds", "data/images")
    plan = forebay.Plan(written.dataset, global_batch_size=256)
    ```

    Args:
        dataset_dir: Where to write the dataset: a directory, or an `s3://` prefix.
        images_dir: The directory that holds one directory per class.
        seed: The seed of the random order the rows are written in, so that rows stored next to
            each other mix classes. `None` keeps the order of the sorted directories and files.
        endpoint: The URL of an S3-compatible service. `None` uses AWS.
        overwrite: Replace a dataset already at `dataset_dir`. Its files are deleted once the new
            dataset is complete.

    Returns:
        An [`Indexed`][forebay.index.Indexed]: the written dataset as `.dataset`.

    Raises:
        FileExistsError: `dataset_dir` holds a dataset and `overwrite` is false, or files that are
            not a dataset's.
        ValueError: `images_dir` has no directory with files in it."""
    from forebay import writer

    dataset_dir, images_dir = path_str(dataset_dir), path_str(images_dir)
    if not os.path.isdir(images_dir):
        hint = swapped("forebay.ingest.images", dataset_dir, images_dir)
        raise FileNotFoundError(f"forebay.ingest.images: no directory {images_dir!r}{hint}")
    check_output("forebay.ingest.images", dataset_dir, overwrite, endpoint, [images_dir])
    classes = sorted(
        d
        for d in os.listdir(images_dir)
        if os.path.isdir(os.path.join(images_dir, d)) and not is_written(images_dir, d)
    )
    files = [
        (os.path.join(images_dir, c, f), y)
        for y, c in enumerate(classes)
        for f in sorted(os.listdir(os.path.join(images_dir, c)))
    ]
    if not files:
        raise ValueError(
            f"forebay.ingest.images: {images_dir!r} has no class directory with files in it"
        )
    shuffled("forebay.ingest.images", files, seed)
    progress = Progress("images", dataset_dir)
    written = writer.write(
        dataset_dir,
        schema(),
        progress.counted(batches([(i, p, y) for i, (p, y) in enumerate(files)])),
        endpoint=endpoint,
        overwrite=overwrite,
        builder="forebay.ingest.images",
    )
    progress.finish()
    return written
