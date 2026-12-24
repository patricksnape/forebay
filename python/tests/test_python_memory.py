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


@pytest.mark.parametrize("on_error", list(forebay.OnError))
@pytest.mark.parametrize("prefetch", [True, False])
def test_an_error_does_not_keep_its_sample(
    tmp_path: Path, prefetch: bool, on_error: forebay.OnError
) -> None:
    probes: list[weakref.ref[_Probe]] = []

    def fail(sample: dict[str, Any]) -> dict[str, Any]:
        sample["probe"] = _Probe()
        probes.append(weakref.ref(sample["probe"]))
        raise ValueError("bad sample")

    pipe = forebay.Pipeline(
        _plan(tmp_path / "ds"), forebay.Python(fail, columns=["x"], on_error=on_error)
    )
    if not prefetch:
        # A Python map runs on the loop's own thread.
        pipe = pipe.map(lambda b: b)
    gc.collect()
    gc.disable()
    try:
        # (every sample of the step fails: replaced ones raise too, from the function's error)
        with pytest.raises((ValueError, forebay.errors.StepFailed)) as caught:
            next(pipe.to_numpy().steps())
        error = caught.value if on_error is forebay.OnError.RAISE else caught.value.__cause__
        assert isinstance(error, ValueError) and error.__traceback__ is not None
        del caught, error
        end = time.monotonic() + 20
        # (the worker threads let go of their last call as they stop)
        while any(p() is not None for p in probes) and time.monotonic() < end:
            time.sleep(0.05)
        assert probes and all(p() is None for p in probes)
    finally:
        gc.enable()


def test_a_replaced_sample_is_freed_while_the_loop_runs(tmp_path: Path) -> None:
    probes: list[weakref.ref[_Probe]] = []

    def fail_on_one(sample: dict[str, Any]) -> dict[str, Any]:
        if sample["row"] == 1:
            sample["probe"] = _Probe()
            probes.append(weakref.ref(sample["probe"]))
            raise ValueError("bad sample")
        return {"n": sample["row"]}

    pipe = forebay.Pipeline(
        _plan(tmp_path / "ds"),
        forebay.Python(fail_on_one, columns=["x"], on_error=forebay.OnError.REPLACE),
    )
    gc.collect()
    gc.disable()
    it = pipe.to_numpy().steps()
    try:
        with pytest.warns(RuntimeWarning, match="bad sample"):
            for _ in range(20):
                next(it)
            # (steps made ahead hold theirs, and a free-threaded worker lets go of its last later)
            end = time.monotonic() + 10
            while any(p() is not None for p in probes[:5]) and time.monotonic() < end:
                next(it)
        assert len(probes) >= 10 and all(p() is None for p in probes[:5])
    finally:
        it.close()
        gc.enable()
