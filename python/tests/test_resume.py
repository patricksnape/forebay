"""Resume semantics: the resume point (load_state_dict) is configuration and is
kept by derived pipelines; iteration progress and caches are per pipeline, so a pipeline derived
from an iterated one starts at the resume point, not at the parent's progress; every iteration of a
pipeline starts at its resume point. CPU only (Python stage)."""
import numpy as np
import pytest

pytest.importorskip("pyarrow")

import forebay as fb  # noqa: E402


@pytest.fixture()
def ds(tmp_path):
    rows = []
    for i in range(40):
        p = tmp_path / f"{i:03d}.bin"
        p.write_bytes(bytes([i]) * 8)
        rows.append({"blob": str(p), "label": i % 4})
    fb.index.table(str(tmp_path), rows, files={"blob": fb.index.File()})
    return str(tmp_path)


def pipe(ds):
    return (fb.Pipeline(fb.Plan(fb.Dataset(ds), global_batch_size=4, seed=3))
            .python(lambda s: {"row": np.int64(s["row"])}).tuned(fb.Tuning(python=fb.tuning.Python(threads=2))))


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
    derived = base.tuned(fb.Tuning(python=fb.tuning.Python(steps_in_flight=1)))  # any builder method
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
    assert rows(q.tuned(fb.Tuning(python=fb.tuning.Python(steps_in_flight=1))), 5) == full[3:]
    assert rows(q, 5) == full[3:]  # again: from the loaded point
    assert q.state_dict()["step"] == 8


def test_iter_start_step(ds):
    full = rows(pipe(ds), 6)
    p = pipe(ds)
    assert rows(p, 2, p.steps(start_step=4)) == full[4:]


def test_plan_pickles_and_refuses_functions(ds):
    import pickle

    plan = fb.Plan(fb.Dataset(ds), global_batch_size=4, seed=3, shuffle=fb.Blocks(4, 2), where="label == 1")
    assert pickle.loads(pickle.dumps(plan)) == plan
    with pytest.raises(TypeError, match="does not serialize Python functions"):
        pickle.dumps(fb.Plan(fb.Dataset(ds), global_batch_size=4, order=fb.Order(lambda e, rng, a: [0, 1, 2, 3])))


def test_state_checks_the_plan(ds, tmp_path):
    import shutil

    p = pipe(ds)
    rows(p, 3)
    state = p.state_dict()
    assert state["step"] == 3 and len(state["plan"]) == 16
    pipe(ds).load_state_dict(state)                          # the same plan
    moved = str(tmp_path.parent / (tmp_path.name + "-moved"))
    shutil.copytree(ds, moved)
    q = fb.Pipeline(fb.Plan(fb.Dataset(moved), global_batch_size=4, seed=3)).python(lambda s: {"v": np.zeros(1)}).to_numpy(None)
    q.load_state_dict(state)                                 # the same rows, elsewhere
    other = fb.Pipeline(fb.Plan(fb.Dataset(ds), global_batch_size=8, seed=3)).python(lambda s: {"v": np.zeros(1)}).to_numpy(None)
    with pytest.raises(ValueError, match=r"global_batch_size: 4 -> 8"):
        other.load_state_dict(state)
    other.load_state_dict({k: v for k, v in state.items() if k not in ("plan", "plan_fields")})   # explicit override
    assert other.state_dict()["step"] == 3


def test_state_survives_torch_load_weights_only(ds):
    torch = pytest.importorskip("torch")
    import io

    p = pipe(ds)
    rows(p, 2)
    buf = io.BytesIO()
    torch.save({"data": p.state_dict()}, buf)
    buf.seek(0)
    assert torch.load(buf, weights_only=True)["data"] == p.state_dict()
