"""Python-side spans of `forebay.trace`'s timeline: the per-batch work on the consumer's side.

They are recorded beside the engines' spans (`_forebay.trace_record`, on the clock of
`time.monotonic_ns`). While nothing records, a span costs one list read: `start()` returns 0 and
`end()` returns at once.
"""

from __future__ import annotations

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
