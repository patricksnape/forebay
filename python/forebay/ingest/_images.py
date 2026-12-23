"""`forebay.ingest.images`: an ImageFolder tree as one dataset of packed images."""

from __future__ import annotations

import os
import pathlib
import warnings
from collections.abc import Iterator, Sequence
from typing import Any, TypeAlias

import numpy as np

from forebay._indexed import Indexed
from forebay._output import check_output, is_written, swapped
from forebay._paths import path_str
from forebay.index._files import OURS, header_sizes
from forebay.ingest._common import Progress, shuffled


def schema() -> dict[str, Any]:
    """The dataset's columns (`forebay.writer` types)."""
    from forebay import writer

    return {
        "id": np.int64,
        "source": str,
        "image": writer.Blob(),
        "label": np.int32,
        "class": writer.Category(),
        "width": np.int32,
        "height": np.int32,
    }


#: A row: the file's path, its class's name and position, and the image's width and height.
_Row: TypeAlias = tuple[str, str, int, tuple[int, int]]


def batches(items: Sequence[_Row], rows: int = 1024) -> Iterator[dict[str, Any]]:
    """The rows of `items` in batches of `rows`, with the images' bytes."""
    for s in range(0, len(items), rows):
        chunk = items[s : s + rows]
        yield {
            "id": list(range(s, s + len(chunk))),
            "source": [p for p, _, _, _ in chunk],
            "image": [pathlib.Path(p).read_bytes() for p, _, _, _ in chunk],
            "label": [y for _, _, y, _ in chunk],
            "class": [c for _, c, _, _ in chunk],
            "width": [w for _, _, _, (w, _) in chunk],
            "height": [h for _, _, _, (_, h) in chunk],
        }


def _files(images_dir: str) -> list[tuple[str, str]]:
    """(path, class name) of every file below a class directory, sorted.

    Files and directories whose names start with a dot are left out, and so are forebay's own."""
    out = []
    for c in os.listdir(images_dir):
        top = os.path.join(images_dir, c)
        if c.startswith(".") or not os.path.isdir(top) or is_written(images_dir, c):
            continue
        for root, dirs, files in os.walk(top, followlinks=True):
            dirs[:] = [d for d in dirs if not d.startswith(".") and not is_written(root, d)]
            out += [(os.path.join(root, f), c) for f in files if not f.startswith(".")]
    return sorted(out, key=lambda x: (x[1], x[0]))


def _readable(images_dir: str, files: Sequence[tuple[str, str]]) -> list[_Row]:
    """The rows of the files that are images. Warns about the others.

    Raises:
        ValueError: None is."""
    sizes = header_sizes([p for p, _ in files])
    there = [(p, c, wh) for (p, c), wh in zip(files, sizes) if wh is not None]
    bad = [p for (p, _), wh in zip(files, sizes) if wh is None]
    some = ", ".join(os.path.relpath(p, images_dir) for p in bad[:3]) + ", ..." * (len(bad) > 3)
    if not there:
        raise ValueError(
            f"forebay.ingest.images: none of the {len(files)} files in the class directories of "
            f"{images_dir!r} is an image that forebay reads ({some})"
        )
    names = sorted({c for _, c, _ in there})
    if bad:
        empty = sorted({c for _, c in files} - set(names))
        warnings.warn(
            f"forebay.ingest.images: left out {len(bad)} of {len(files)} files, which are not "
            f"images that forebay reads ({some})"
            + (f". No class has the name {', '.join(empty[:3])}: no images" if empty else ""),
            skip_file_prefixes=OURS,
        )
    label = {c: y for y, c in enumerate(names)}
    return [(p, c, label[c], wh) for p, c, wh in there]


def images(
    dataset_dir: str | os.PathLike[str],
    images_dir: str | os.PathLike[str],
    *,
    seed: int | None = 0,
    endpoint: str | None = None,
    overwrite: bool = False,
) -> Indexed:
    """Write a dataset from an ImageFolder tree: one directory per class, holding its images.

    Each row has the image file's bytes, unchanged, as the column `image`, with `class` (the name of
    the directory), `label` (its position in the sorted names), `width`, `height` and `source`, the
    file's path. A class's images can be in directories of their own below it. To read the images
    where they are instead, use [`forebay.index.files`][forebay.index.files].

    A file is an image when forebay can read a width and height from its header, whatever its name.
    Other files are left out with a warning, and so are directories without images. Files and
    directories whose names start with a dot are left out without one.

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
        ValueError: No directory in `images_dir` has an image in it."""
    from forebay import writer

    dataset_dir, images_dir = path_str(dataset_dir), path_str(images_dir)
    if not os.path.isdir(images_dir):
        hint = swapped("forebay.ingest.images", dataset_dir, images_dir)
        raise FileNotFoundError(f"forebay.ingest.images: no directory {images_dir!r}{hint}")
    check_output("forebay.ingest.images", dataset_dir, overwrite, endpoint, [images_dir])
    files = _files(images_dir)
    if not files:
        raise ValueError(
            f"forebay.ingest.images: {images_dir!r} has no class directory with files in it: the "
            "images must be in one directory per class"
        )
    rows = shuffled("forebay.ingest.images", _readable(images_dir, files), seed)
    progress = Progress("images", dataset_dir)
    written = writer.write(
        dataset_dir,
        schema(),
        progress.counted(batches(rows)),
        endpoint=endpoint,
        overwrite=overwrite,
        builder="forebay.ingest.images",
    )
    progress.finish()
    return written
