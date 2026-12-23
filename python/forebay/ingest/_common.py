"""What the functions of `forebay.ingest` share: their input paths, row order and progress."""

from __future__ import annotations

import glob
import os
import random
import time
from collections.abc import Iterator, Sequence
from typing import Any

from forebay import log
from forebay._checks import from_zero
from forebay._output import swapped
from forebay._paths import path_str


def expand(
    where: str,
    paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    dest: str | os.PathLike[str],
) -> list[str]:
    """The files and directories that `paths` names: one path or glob, or a list of paths.

    `where` names the argument in messages, and `dest` is where the dataset goes.

    Raises:
        FileNotFoundError: A path does not exist.
        ValueError: There are none."""
    if isinstance(paths, os.PathLike):
        paths = path_str(paths)
    if isinstance(paths, str) and any(c in paths for c in "*?[") and not os.path.exists(paths):
        found = sorted(glob.glob(paths, recursive=True))
        if not found:
            raise ValueError(f"{where}: no files match {paths!r}")
        return found
    listed = [paths] if isinstance(paths, str) else [path_str(p) for p in paths]
    if not listed:
        raise ValueError(f"{where}: the list is empty")
    for p in listed:
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"{where}: no file or directory {p!r}{swapped(where.split('(')[0], dest, p)}"
            )
    return listed


def shuffled(where: str, rows: list[Any], seed: int | None) -> list[Any]:
    """`rows` in the random order of `seed`, or as they are when it is `None`."""
    if seed is not None:
        from_zero(seed, f"{where}(seed=)")
        random.Random(seed).shuffle(rows)
    return rows


class Progress:
    """Counts the rows of one ingest in `forebay.log`: every minute, and at the end."""

    def __init__(self, what: str, dataset_dir: str) -> None:
        self.what, self.dataset_dir = what, dataset_dir
        self.done, self.logged = 0, time.perf_counter()

    def add(self, rows: int) -> None:
        """Count `rows` more."""
        self.done += rows
        if (now := time.perf_counter()) - self.logged >= log._progress_s:
            self.logged = now
            self._log("read for")

    def counted(self, batches: Iterator[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        """`batches`, each counted by the length of its first column."""
        for b in batches:
            yield b
            self.add(len(next(iter(b.values()))))

    def finish(self) -> None:
        """Log the total."""
        self._log("written to")

    def _log(self, verb: str) -> None:
        log._emit(log.Level.INFO, "ingest", f"{self.done:,} {self.what} {verb} {self.dataset_dir}")
