"""Reading the files that `forebay.index` and `forebay.ingest` are given: errors name the file."""

from __future__ import annotations

import collections
import contextlib
import json
import os
import struct
import tarfile
import warnings
import zipfile
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from typing import Any


#: The package's own frames, which warnings skip to name the caller's line.
OURS = (os.path.dirname(os.path.abspath(__file__)),)

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".avif", ".webp", ".tif", ".tiff", ".jp2", ".j2k", ".j2c")

#: Extensions of image formats that forebay does not read.
OTHER_IMAGE_EXT = (*(".bmp", ".gif", ".heic", ".heif", ".ico", ".jxl", ".pgm", ".ppm", ".psd"),)

#: What Python's and the engine's readers raise for a file that is not of their kind.
_UNREADABLE = (
    ValueError,
    OSError,
    EOFError,
    LookupError,
    OverflowError,
    RuntimeError,
    struct.error,
    tarfile.TarError,
    zipfile.BadZipFile,
)


@contextlib.contextmanager
def reading(path: str, kind: str) -> Generator[None]:
    """Name `path`, and the `kind` of file it was read as, in the error of a bad file.

    Raises:
        ValueError: The file cannot be read as `kind`."""
    try:
        yield
    except (FileNotFoundError, PermissionError, ImportError):
        raise
    except _UNREADABLE as e:
        raise ValueError(f"{path}: cannot be read as {kind}: {str(e) or type(e).__name__}") from e


def check_names(where: str, given: Iterable[str], have: Iterable[str], place: str) -> None:
    """Check that every name of `given` is one of `have`, the names in `place`.

    Raises:
        ValueError: One is not. The message lists those there are."""
    names = list(dict.fromkeys(have))
    if missing := [c for c in dict.fromkeys(given) if c not in names]:
        raise ValueError(
            f"{where}: no {', '.join(map(repr, missing))} in {place} (have "
            f"{', '.join(map(repr, names)) or 'none'})"
        )


def json_object(text: str | bytes, path: str, line: int) -> dict[str, Any]:
    """The object on line `line` (from 1) of a JSONL file.

    Raises:
        ValueError: The line is not JSON, or not an object."""
    try:
        row = json.loads(text)
    except ValueError as e:
        raise ValueError(f"{path}, line {line}: not JSON: {e}") from None
    if not isinstance(row, dict):
        raise ValueError(f"{path}, line {line}: a JSON {type(row).__name__}, not an object")
    return row


def json_rows(lines: Iterable[str], path: str) -> Iterator[tuple[int, dict[str, Any]]]:
    """(line number, object) of every line that is not blank."""
    for i, line in enumerate(lines, 1):
        if line.strip():
            yield i, json_object(line, path, i)


#: How compressed files start.
COMPRESSED = {
    b"\x1f\x8b": "a gzip file",
    b"\x28\xb5\x2f\xfd": "a Zstandard file",
    b"BZh": "a bzip2 file",
    b"\xfd7zXZ\0": "an xz file",
    b"PK\x03\x04": "a ZIP file",
}


def not_text(head: bytes) -> str:
    """What a file that starts with `head` is, or "" when it can be text."""
    for magic, what in COMPRESSED.items():
        if head.startswith(magic):
            return what
    if head.startswith(b"PAR1"):
        return "a Parquet file"
    return "a binary file or UTF-16 text" if b"\0" in head else ""


def class_list(
    where: str, used: Iterable[str], folders: Iterable[str], classes: Sequence[str] | None
) -> list[str]:
    """The class names in label order, of the classes that samples have and the class folders.

    A folder without samples keeps its place, so the labels are those of the same tree with samples
    in every folder.

    Args:
        where: The function, for messages.
        used: The classes that samples have.
        folders: The class folders that are there.
        classes: The caller's names in label order. `None` sorts the names there are.

    Raises:
        ValueError: A folder is not in `classes`, or `classes` has a name twice."""
    there = set(used)
    names = there | set(folders)
    if classes is None:
        if empty := sorted(names - there):
            warnings.warn(
                f"{where}: no samples in {len(empty)} class folders ({', '.join(empty[:3])}"
                f"{', ...' if len(empty) > 3 else ''}). They keep their numbers among the "
                f"{len(names)} classes",
                skip_file_prefixes=OURS,
            )
        return sorted(names)
    order = [str(c) for c in classes]
    if len(set(order)) != len(order):
        twice = sorted({c for c in order if order.count(c) > 1})
        raise ValueError(f"{where}(classes=): {', '.join(map(repr, twice[:5]))} listed twice")
    if unknown := sorted(names - set(order)):
        raise ValueError(f"{where}: classes {unknown[:5]} are not in classes= ({len(order)} names)")
    return order


def by_extension(paths: Iterable[str]) -> str:
    """How many of `paths` have each extension: `3 .txt, 1 .json, 2 without an extension`."""
    n = collections.Counter(os.path.splitext(p)[1].lower() for p in paths)
    return ", ".join(f"{k} {e or 'without an extension'}" for e, k in n.most_common())


#: How the image files start that forebay reads, and those of formats it does not read.
_READ = (
    *((b"\xff\xd8\xff", "JPEG"), (b"\x89PNG", "PNG"), (b"II*\0", "TIFF"), (b"MM\0*", "TIFF")),
    *((b"\0\0\0\x0cjP  ", "JPEG 2000"), (b"\xff\x4f\xff\x51", "JPEG 2000")),
)
_NOT_READ = (
    *((b"BM", "BMP"), (b"GIF8", "GIF"), (b"8BPS", "PSD"), (b"\0\0\1\0", "ICO")),
    *((b"P5\n", "PGM"), (b"P6\n", "PPM"), (b"\xff\x0a", "JPEG XL"), (b"\0\0\0\x0cJXL ", "JPEG XL")),
)
_HEIC = {b"heic", b"heix", b"hevc", b"mif1", b"msf1"}


def _image_format(head: bytes) -> tuple[str, bool] | None:
    """The image format that `head` starts, and whether forebay reads it, or `None`."""
    if head[4:8] == b"ftyp":
        brand = head[8:12]
        if brand in (b"avif", b"avis"):
            return "AVIF", True
        return ("HEIC", False) if brand in _HEIC else None
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "WebP", True
    for known, read in ((_READ, True), (_NOT_READ, False)):
        for magic, name in known:
            if head.startswith(magic):
                return name, read
    return None


def is_image(head: bytes) -> bool:
    """Whether a file that starts with `head` is an image, of any format known here."""
    return _image_format(head) is not None


def not_images(bad: Mapping[str, bytes], relative_to: str = "") -> str:
    """What the files of `bad` (path: first bytes) are, whose header is not one that forebay reads.

    Such as `3 are no images (2 .txt, 1 .json), 1 is of a format that forebay does not read (BMP):
    a/notes.txt, ...`."""
    other: list[str] = []
    formats: collections.Counter[str] = collections.Counter()
    damaged: collections.Counter[str] = collections.Counter()
    for p, head in bad.items():
        found = _image_format(head)
        if found is None:
            if p.lower().endswith(IMAGE_EXT):
                damaged[os.path.splitext(p)[1].lower()] += 1
            else:
                other.append(p)
        else:
            (damaged if found[1] else formats)[found[0]] += 1

    def counts(c: collections.Counter[str]) -> str:
        return ", ".join(f"{k} {name}" for name, k in c.most_common())

    parts = [
        f"not images: {by_extension(other)}" if other else "",
        f"images of a format that forebay does not read: {counts(formats)}" if formats else "",
        f"damaged images: {counts(damaged)}" if damaged else "",
    ]
    shown = [os.path.relpath(p, relative_to) if relative_to else p for p in list(bad)[:3]]
    return (
        "; ".join(p for p in parts if p)
        + f" (such as {', '.join(shown)}{', ...' if len(bad) > 3 else ''})"
    )
