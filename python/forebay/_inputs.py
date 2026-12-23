"""Reading the files that `forebay.index` and `forebay.ingest` are given: errors name the file."""

from __future__ import annotations

import contextlib
import json
import struct
import tarfile
import zipfile
from collections.abc import Generator, Iterable, Iterator
from typing import Any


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
