"""Resume semantics: the resume point (load_state_dict / iter(start_step)) is configuration and is
kept by derived pipelines; iteration progress and caches are per pipeline, so a pipeline derived
from an iterated one starts at the resume point, not at the parent's progress; every iteration of a
pipeline starts at its resume point. CPU only (Python stage)."""
import numpy as np
import pytest

pytest.importorskip("pyarrow")

import forebay as fb  # noqa: E402
from forebay.tools.index_files import File, index_table  # noqa: E402


@pytest.fixture()
def ds(tmp_path):
    rows = []
    for i in range(40):
        p = tmp_path / f"{i:03d}.bin"
        p.write_bytes(bytes([i]) * 8)
        rows.append({"blob": str(p), "label": i % 4})
    index_table(str(tmp_path), rows, files={"blob": File()})
    return str(tmp_path)


def pipe(ds):
    return (fb.Pipeline(fb.Plan(fb.Dataset(ds), batch=4, seed=3))
            .python(lambda s: {"row": np.int64(s["row"])}, threads=2))


def rows(p, n, it=None):
    it = it or iter(p)
    out = []
    for i, (step, b) in enumerate(it):
        out.append((step, [int(x) for x in b["row"]]))
        if i == n - 1:
            break
    it.close()
    return out


def test_derived_pipeline_starts_at_resume_point_not_parent_progress(ds):
    base = pipe(ds)
    first = rows(base, 5)
    assert base.state_dict()["step"] == 5
    derived = base.tuned(fb.Tuning(steps_in_flight=1))  # any builder method
    assert derived.state_dict()["step"] == 0
    assert rows(derived, 5) == first


def test_iterating_twice_restarts(ds):
    p = pipe(ds)
    a = rows(p, 3)
    assert rows(p, 3) == a


def test_loaded_resume_point_is_kept_by_derived(ds):
    full = rows(pipe(ds), 8)
    p = pipe(ds)
    rows(p, 3)
    sd = p.state_dict()
    q = pipe(ds)
    q.load_state_dict(sd)
    assert rows(q, 5) == full[3:]
    assert rows(q.tuned(fb.Tuning(steps_in_flight=1)), 5) == full[3:]
    assert rows(q, 5) == full[3:]  # again: from the loaded point
    assert q.state_dict()["step"] == 8


def test_iter_start_step(ds):
    full = rows(pipe(ds), 6)
    p = pipe(ds)
    assert rows(p, 2, p.iter(start_step=4)) == full[4:]
