"""Python-side spans of `forebay.trace`'s timeline: the per-batch work on the consumer's side.

They are recorded beside the engines' spans (`_forebay.trace_record`, on the clock of
`time.monotonic_ns`). While nothing records, a span costs one list read: `start()` returns 0 and
`end()` returns at once.
"""

from __future__ import annotations

import gzip
import os
import re
import shutil
import sys
import time
from collections.abc import Callable
from typing import Any, TypeVar

from forebay import _forebay

T = TypeVar("T")

#: Whether `forebay.trace` records (one element: read without a lookup of the module's globals).
RECORDING = [False]


def start() -> int:
    """Now, while `forebay.trace` records, else 0: the start of a span."""
    return time.monotonic_ns() if RECORDING[0] else 0


def end(name: str, t0: int) -> None:
    """Record the span `name` from `t0` (a `start()`) to now.

    Nothing is recorded for a span started while not recording."""
    if t0:
        _forebay.trace_record(name, t0, time.monotonic_ns())


def next_batch(lane: Any, of: Callable[[Any], T]) -> T:
    """`of(engine.next())`: an engine's next output made a batch.

    The span `python.batch` times `of`, which wraps the engine's arrays for the array library; the
    wait for the engine is the engine's own span."""
    got = lane.next()
    t0 = start()
    out = of(got)
    end("python.batch", t0)
    return out


def torch_profiler() -> Any:
    """The module `torch.autograd.profiler` while a torch profiler records in this process.

    None otherwise. It never imports torch."""
    m = sys.modules.get("torch.autograd.profiler")
    return m if m is not None and getattr(m, "_is_profiler_enabled", False) else None


#: How much of each end of a torch trace is read for its clock and its window.
_ENDS = 1 << 20
_BASE = re.compile(rb'"baseTimeNanoseconds"\s*:\s*(\d+)')
_EVENTS = re.compile(rb'"traceEvents"\s*:\s*\[')
#: The event that spans what the profiler recorded.
_WINDOW = re.compile(
    rb'"name"\s*:\s*"PyTorch Profiler[^"]*"[^{}]*?"ts"\s*:\s*([\d.]+)\s*,\s*"dur"\s*:\s*([\d.]+)'
)
_PROCESS = (
    b'{"ph":"M","name":"process_name","pid":"forebay","tid":0,"args":{"name":"forebay"}},\n'
    b'{"ph":"M","name":"process_sort_index","pid":"forebay","tid":0,"args":{"sort_index":-1}}'
)


def add_to_torch_trace(path: str | os.PathLike[str]) -> int:
    """`forebay.add_to_torch_trace`: the recorded spans, put before the file's own events.

    The rest of the file is copied, not parsed: these files reach gigabytes."""
    if not RECORDING[0]:
        raise RuntimeError(
            "forebay.add_to_torch_trace: nothing is recorded; put the profiled loop, and this "
            "call, inside `with forebay.trace():`"
        )
    path = os.fspath(path)
    opened: Any = gzip.open if path.endswith(".gz") else open
    # Of the wall clock less the monotonic one, now: the profiler has just stopped.
    offset = time.time_ns() - time.monotonic_ns()
    tail = b""
    with opened(path, "rb") as f:
        head = f.read(_ENDS)
        while block := f.read(_ENDS):
            tail = tail[-_ENDS:] + block
    events = _EVENTS.search(head)
    if events is None:
        raise ValueError(f"forebay.add_to_torch_trace: {path} is not a trace of torch.profiler")
    base = int(m[1]) if (m := _BASE.search(head)) else 0
    shift = offset - base
    start, end = 0, time.monotonic_ns()
    if window := list(_WINDOW.finditer(head + tail)):
        at, wide = (float(x) for x in window[-1].groups())
        start = max(int(at * 1e3) - shift, 0)
        end = start + int(wide * 1e3)
    spans, n = _forebay.trace_events(start, end, '"forebay"', shift)
    if not n:
        return 0
    with opened(path, "rb") as f:
        rest = f.read(events.end() + 1024)[events.end() :]
        empty = rest.lstrip().startswith(b"]")
        new = f"{path}.forebay.gz" if path.endswith(".gz") else f"{path}.forebay"
        try:
            with opened(new, "wb") as out:
                out.write(head[: events.end()] + _PROCESS + b",\n" + spans)
                out.write((b"" if empty else b",\n") + rest)
                shutil.copyfileobj(f, out, _ENDS)
            os.replace(new, path)
        except BaseException:
            if os.path.exists(new):
                os.remove(new)
            raise
    return n
