"""`Loader(placement=)`: where a pipeline's threads may run."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay import tuning

pytestmark = pytest.mark.skipif(
    not hasattr(os, "sched_getaffinity"), reason="needs Linux thread affinity"
)


def _threads() -> dict[str, set[int]]:
    """The CPUs each thread of this process may run on."""
    out = {}
    for tid in os.listdir("/proc/self/task"):
        try:
            out[tid] = os.sched_getaffinity(int(tid))
        except ProcessLookupError:
            pass
    return out


def _pipe(d: Path) -> forebay.Pipeline:
    with forebay.writer.Writer(str(d), {"x": forebay.writer.Tensor("float32", (8,))}) as w:
        w.write({"x": [np.full(8, i, np.float32) for i in range(64)]})
    plan = forebay.Plan(forebay.Dataset(str(d)), global_batch_size=8, seed=0)
    return forebay.Pipeline(plan, forebay.Tensor("x"))


def test_threads_run_beside_the_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    allowed = os.sched_getaffinity(0)
    if len(allowed) < 2:
        pytest.skip("needs two CPUs")
    near = set(sorted(allowed)[: len(allowed) // 2])
    monkeypatch.setattr(tuning, "loop_cache_cpus", lambda: near)
    pipe = _pipe(tmp_path / "ds")
    want = {step: b["x"].copy() for step, b in pipe.to_numpy().epoch(0)}
    before = _threads()
    near_loop = forebay.Tuning(loader=tuning.Loader(placement=forebay.options.Placement.LOOP_CACHE))
    got = {}
    it = pipe.to_numpy(tuning=near_loop).steps()
    for step, b in it:
        got[step] = b["x"].copy()
        if step == 0:
            started = {t: c for t, c in _threads().items() if t not in before}
            assert started and all(c <= near for c in started.values())
            assert os.sched_getaffinity(0) == allowed
        if step == len(want) - 1:
            break
    it.close()
    assert all(np.array_equal(got[s], want[s]) for s in want)


def test_placement_is_saved(tmp_path: Path) -> None:
    t = forebay.Tuning(loader=tuning.Loader(placement=forebay.options.Placement.LOOP_CACHE))
    assert forebay.Tuning.load(t.save(str(tmp_path / "t.json"))) == t


def test_the_loop_cache_is_a_part_of_the_allowed_cpus() -> None:
    near = tuning.loop_cache_cpus()
    assert near is None or near < os.sched_getaffinity(0)
