"""What a loop keeps about its own speed, and the lines it logs from it.

A batch adds one count to each of two fixed-size histograms, so the percentiles cover the whole run
in constant memory."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from forebay import _forebay

if TYPE_CHECKING:
    from forebay import _Stats


def ms(counts: Sequence[int], share: float) -> float:
    """The time in ms that `share` of a histogram's times do not exceed; 0 when it is empty."""
    rank = max(math.ceil(share * sum(counts)), 1)
    for i, n in enumerate(counts):
        rank -= n
        if rank <= 0:
            return 1e3 * _forebay.LoopTimes.seconds(i)
    return 0.0


class Mark:
    """A loop's counters at one moment: what the next progress line counts from."""

    __slots__ = ("at", "samples", "wait_s", "waits")

    def __init__(self, st: _Stats) -> None:
        self.at, self.samples, self.wait_s = st["last"], st["samples"], st["wait_s"]
        self.waits = st["times"].counts()[0]


def _ms(counts: Sequence[int]) -> str:
    return f"p50 {ms(counts, 0.5):.3g} ms, p95 {ms(counts, 0.95):.3g} ms"


def _gpu_busy(st: _Stats) -> str:
    """Says so when the GPU was busy with earlier steps for most of the waiting."""
    busy = st.get("busy_s", 0.0) > 0.5 * max(st.get("checked_s", 0.0), 1e-9)
    return " with the GPU still busy" if busy else ""


def progress(step: int, st: _Stats, mark: Mark) -> str:
    """The loop since `mark`, in one line."""
    wall = max(st["last"] - mark.at, 1e-9)
    waits = [n - before for n, before in zip(st["times"].counts()[0], mark.waits)]
    return (
        f"step {step:,}: {(st['samples'] - mark.samples) / wall:,.0f} samples/s in the last "
        f"{wall:.0f} s, {100 * (st['wait_s'] - mark.wait_s) / wall:.0f}% of it waiting for data"
        f"{_gpu_busy(st)} "
        f"({_ms(waits)})"
    )


def summary(what: str, st: _Stats) -> str:
    """The whole loop in one line.

    Its rate and percentiles leave out the first batch, which waits for start-up."""
    first = st.get("first", st["last"])
    head = (
        f"{what}: {st['steps']:,} batches, {st['samples']:,} samples in "
        f"{st['last'] - st['t0']:.1f} s, the first after {first - st['t0']:.1f} s"
    )
    if st["steps"] > 1:
        wall = max(st["last"] - first, 1e-9)
        waits, steps = st["times"].counts()
        waited = st["wait_s"] - st.get("first_wait", 0.0)
        head += (
            f"; {(st['samples'] - st.get('first_samples', 0)) / wall:,.0f} samples/s, "
            f"step {_ms(steps)}, "
            f"{100 * waited / wall:.0f}% waiting for data{_gpu_busy(st)} ({_ms(waits)})"
        )
    failed = st.get("failures", 0)
    return head + (f"; {failed:,} samples failed" if failed else "")
