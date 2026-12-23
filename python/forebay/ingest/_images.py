"""`forebay.ingest.images`: an ImageFolder tree as one dataset of packed images."""

from __future__ import annotations

import os
import pathlib
import warnings
from collections.abc import Iterator, Sequence
from typing import Any, TypeAlias

import numpy as np

from forebay._indexed import Indexed
from forebay._inputs import IMAGE_EXT, OURS, class_list, not_images
from forebay._output import check_output, is_written, swapped
from forebay._paths import path_str
from forebay.index._files import header_sizes
from forebay.ingest._common import Progress, shuffled


def schema(classes: Sequence[str]) -> dict[str, Any]:
    """The dataset's columns (`forebay.writer` types), with the class names in label order."""
    from forebay import writer

    return {
        "id": np.int64,
        "source": str,
        "image": writer.Blob(),
        "label": np.int32,
        "class": writer.Category(classes),
        "width": np.int32,
        "height": np.int32,
    }


_Size: TypeAlias = tuple[int, int]
#: A row: the file's path, its class's name and position, and the image's width and height.
_Row: TypeAlias = tuple[str, str, int, _Size]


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


def _raise(e: OSError) -> None:
    raise e


def _files(images_dir: str) -> tuple[list[str], list[tuple[str, str]]]:
    """The class folders of `images_dir`, and (path, class name) of every file in them, sorted.

    Files and folders whose names start with a dot are left out, and so are forebay's own.

    Raises:
        OSError: A folder cannot be read."""
    folders, out = [], []
    for c in sorted(os.listdir(images_dir)):
        top = os.path.join(images_dir, c)
        if c.startswith(".") or not os.path.isdir(top) or is_written(images_dir, c):
            continue
        folders.append(c)
        for root, dirs, files in os.walk(top, followlinks=True, onerror=_raise):
            dirs[:] = [d for d in dirs if not d.startswith(".") and not is_written(root, d)]
            out += [(os.path.join(root, f), c) for f in files if not f.startswith(".")]
    return folders, sorted(out, key=lambda x: (x[1], x[0]))


def _readable(images_dir: str, files: Sequence[tuple[str, str]]) -> list[tuple[str, str, _Size]]:
    """(path, class name, size) of the files that are images. Warns about the others.

    Raises:
        OSError: A file cannot be read.
        ValueError: None is an image."""
    there: list[tuple[str, str, _Size]] = []
    bad: dict[str, bytes] = {}
    for (p, c), size in zip(files, header_sizes([p for p, _ in files])):
        if isinstance(size, OSError):
            raise size
        if isinstance(size, bytes):
            bad[p] = size
        else:
            there.append((p, c, size))
    if not there:
        raise ValueError(
            f"forebay.ingest.images: none of the {len(files)} files in the class folders of "
            f"{images_dir!r} is an image that forebay reads: {not_images(bad, images_dir)}"
        )
    if bad:
        warnings.warn(
            f"forebay.ingest.images: left out {len(bad)} of {len(files)} files: "
            f"{not_images(bad, images_dir)}",
            skip_file_prefixes=OURS,
        )
    return there


def _warn_loose(images_dir: str) -> None:
    """Warn about the images that are directly in `images_dir`, in no class."""
    loose = [
        f
        for f in sorted(os.listdir(images_dir))
        if f.lower().endswith(IMAGE_EXT)
        and not f.startswith(".")
        and os.path.isfile(os.path.join(images_dir, f))
    ]
    if loose:
        warnings.warn(
            f"forebay.ingest.images: left out {len(loose)} images that are directly in "
            f"{images_dir!r}, in no class folder (such as {', '.join(loose[:3])})",
            skip_file_prefixes=OURS,
        )


def images(
    dataset_dir: str | os.PathLike[str],
    images_dir: str | os.PathLike[str],
    *,
    classes: Sequence[str] | None = None,
    seed: int | None = 0,
    endpoint: str | None = None,
    overwrite: bool = False,
) -> Indexed:
    """Write a dataset from an ImageFolder tree: one directory per class, holding its images.

    Each row has the image file's bytes, unchanged, as the column `image`, with `class` (the name of
    the directory), `label` (its position in the list of classes), `width`, `height` and `source`,
    the file's path. A class's images can be in directories of their own below it. To read the
    images where they are instead, use [`forebay.index.files`][forebay.index.files].

    A file is an image when its header has a width and height that forebay can read, whatever its
    name. Other files are left out with a warning that counts them, and so are images directly in
    `images_dir`. Files and folders whose names start with a dot are left out without one. A class
    folder without images keeps its number, with a warning.

    ```python
    written = forebay.ingest.images("data/ds", "data/images")
    plan = forebay.Plan(written.dataset, global_batch_size=256)
    ```

    Args:
        dataset_dir: Where to write the dataset: a directory, or an `s3://` prefix.
        images_dir: The directory that holds one directory per class.
        classes: The class names in label order, for example another split's
            (`forebay.Dataset(train).classes`), so that the same class has the same label in both.
            `None` sorts the names of the folders.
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
        OSError: A file or folder cannot be read.
        ValueError: No folder in `images_dir` has an image in it, or one is not in `classes`."""
    from forebay import writer

    dataset_dir, images_dir = path_str(dataset_dir), path_str(images_dir)
    if not os.path.isdir(images_dir):
        hint = swapped("forebay.ingest.images", dataset_dir, images_dir)
        raise FileNotFoundError(f"forebay.ingest.images: no directory {images_dir!r}{hint}")
    check_output("forebay.ingest.images", dataset_dir, overwrite, endpoint, [images_dir])
    folders, files = _files(images_dir)
    if not files:
        raise ValueError(
            f"forebay.ingest.images: {images_dir!r} has no class directory with files in it: the "
            "images must be in one directory per class"
        )
    _warn_loose(images_dir)
    there = _readable(images_dir, files)
    names = class_list("forebay.ingest.images", {c for _, c, _ in there}, folders, classes)
    label = {c: y for y, c in enumerate(names)}
    rows = [(p, c, label[c], size) for p, c, size in there]
    shuffled("forebay.ingest.images", rows, seed)
    progress = Progress("images", dataset_dir)
    written = writer.write(
        dataset_dir,
        schema(names),
        progress.counted(batches(rows)),
        endpoint=endpoint,
        overwrite=overwrite,
        builder="forebay.ingest.images",
    )
    progress.finish()
    return written
