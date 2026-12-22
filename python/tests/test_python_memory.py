"""A pipeline of rows holds one set of read buffers, and frees it with the loop, errors included."""

from __future__ import annotations

import gc
import time
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay


def _plan(d: Path) -> forebay.Plan:
    with forebay.writer.Writer(str(d), {"x": forebay.writer.Tensor("float32", (4,))}) as w:
        w.write({"x": [np.full(4, i, np.float32) for i in range(8)]})
    return forebay.Plan(forebay.Dataset(str(d)), global_batch_size=4, seed=0)


@pytest.mark.parametrize(
    "source", [forebay.Bytes("x"), forebay.Python(lambda s: {"n": len(s["x"])}, columns=["x"])]
)
def test_the_planner_reads_nothing(tmp_path: Path, source: Any) -> None:
    pipe = forebay.Pipeline(_plan(tmp_path / "ds"), source).to_numpy()
    assert len(list(pipe.epoch(0))) == 2
    planner: Any = pipe._state["_planner"]
    with pytest.raises(Exception, match="reads no blob"):
        planner.read([0])


class _Probe:
    """Stands for a sample's read buffer: alive as long as the sample is."""


@pytest.mark.parametrize("prefetch", [True, False])
def test_an_error_does_not_keep_its_sample(tmp_path: Path, prefetch: bool) -> None:
    probes: list[weakref.ref[_Probe]] = []

    def fail(sample: dict[str, Any]) -> dict[str, Any]:
        sample["probe"] = _Probe()
        probes.append(weakref.ref(sample["probe"]))
        raise ValueError("bad sample")

    pipe = forebay.Pipeline(_plan(tmp_path / "ds"), forebay.Python(fail, columns=["x"]))
    if not prefetch:
        # A Python map runs on the loop's own thread.
        pipe = pipe.map(lambda b: b)
    gc.collect()
    gc.disable()
    try:
        with pytest.raises(ValueError, match="bad sample") as caught:
            next(iter(pipe.to_numpy()))
        del caught
        end = time.monotonic() + 20
        # (the worker threads let go of their last call as they stop)
        while any(p() is not None for p in probes) and time.monotonic() < end:
            time.sleep(0.05)
        assert probes and all(p() is None for p in probes)
    finally:
        gc.enable()
