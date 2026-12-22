"""Samples that fail to decode, in datasets that are otherwise as indexed.

A file whose size changed after indexing, or an array of more rows than `pad=`, stops the run: a
test of failed samples needs bytes that are bad but expected."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from forebay import writer


def garble(path: str | os.PathLike[str]) -> None:
    """Overwrite a file with garbage that keeps its first 8 bytes, its size and its times."""
    p = Path(path)
    st = p.stat()
    head = p.read_bytes()[:8]
    p.write_bytes((head + bytes(range(256)) * (st.st_size // 256 + 1))[: st.st_size])
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))


@contextmanager
def corrupt_arrays(column: str, rows: tuple[int, ...]) -> Iterator[None]:
    """While active, `forebay.writer` stores garbage for `rows` of `column`.

    The garbage is 7 bytes: no whole row of an array, and no codec's header. The rows are counted
    from the first one written."""
    real, seen = writer._tensor_bytes, iter(range(1 << 30))

    def tensor_bytes(name: str, t: writer.Tensor, v: object) -> bytes:
        bad = name == column and next(seen) in rows
        return b"garbage" if bad else real(name, t, v)

    with pytest.MonkeyPatch.context() as m:
        m.setattr(writer, "_tensor_bytes", tensor_bytes)
        yield
