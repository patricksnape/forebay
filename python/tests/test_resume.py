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


def test_a_state_names_the_data_its_iterator_read(tmp_path):
    """Indexed again while an iterator reads (same names, same sizes, new pixels): the iterator's state names the
    data it read, so resuming on the new index is refused; a state saved on the new index resumes."""
    from PIL import Image

    def write(base):
        (tmp_path / "img").mkdir(exist_ok=True)
        for i in range(8):
            Image.fromarray(np.full((8, 8, 3), base + i, np.uint8)).save(tmp_path / "img" / f"{i}.png")
        fb.index.files(str(tmp_path / "ds"), str(tmp_path / "img" / "*.png"))

    def pipe():
        plan = fb.Plan(fb.Dataset(str(tmp_path / "ds")), global_batch_size=2, shuffle=fb.Shuffle.NONE)
        return fb.Pipeline(plan).image().to_numpy()

    write(0)
    # (every public iterator: the step stream, a finite epoch, and the trainer-facing Epochs)
    for iterate in (lambda q: q.steps(), lambda q: q.epoch(0), lambda q: iter(fb.Epochs(q))):
        write(0)
        p = pipe()
        it = iterate(p)
        next(it), next(it)
        write(100)
        state = p.state_dict()
        it.close()
        with pytest.raises(ValueError, match="indexed again"):
            pipe().load_state_dict(state)
    p2 = pipe()
    it = p2.steps()
    next(it)
    fresh = p2.state_dict()
    it.close()
    pipe().load_state_dict(fresh)
    pipe().load_state_dict({k: v for k, v in state.items() if k != "data"})  # (the override)


@pytest.fixture()
def clips(tmp_path):
    """Twelve 250 ms clips."""
    import wave

    paths = []
    for i in range(12):
        p = tmp_path / f"{i}.wav"
        with wave.open(str(p), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes((np.sin(np.arange(2000) / (9 + i)) * 8000).astype(np.int16).tobytes())
        paths.append(str(p))
    fb.index.table(str(tmp_path / "ds"), {"audio": paths, "duration": [0.25] * 12, "label": [0] * 12},
                   files={"audio": fb.index.File()})
    return str(tmp_path / "ds")


def budgeted(ds, world_size=1, rank=0, buckets=None, seconds=0.5):
    plan = fb.Plan(fb.Dataset(ds), global_batch_size=12, seed=1, world_size=world_size, rank=rank,
                   shuffle=fb.Shuffle.NONE)
    return fb.Pipeline(plan).audio(rate=8000, max_seconds=0.25, buckets=buckets,
                                   budget=fb.Budget(seconds=seconds, flush_epochs=True)).to_numpy()


def test_a_budget_state_resumes_on_its_world_size_and_is_refused_on_another(clips):
    """A budget's batches depend on the world size: two ranks deliver [0, 1] and [2, 3] at step 0, so step 1 on one
    rank ([2, 3]) would repeat them. The state is refused there, and resumes exactly on two ranks."""
    states = []
    for r in (0, 1):
        p = budgeted(clips, 2, r)
        assert rows(p, 1) == [(0, [2 * r, 2 * r + 1])]
        states.append(p.state_dict())
    assert states[0]["step"] == 1 and states[0]["ranks"] == 2
    one = budgeted(clips)
    with pytest.raises(ValueError, match="saved at step 1 on 2 ranks"):
        one.load_state_dict(states[0])
    assert rows(one, 1) == [(0, [0, 1])]  # (a refused state leaves the pipeline as it was)
    # (loaded before the lane is chosen: refused as the budget is added)
    bare = fb.Pipeline(fb.Plan(fb.Dataset(clips), global_batch_size=12, seed=1, shuffle=fb.Shuffle.NONE))
    bare.load_state_dict({k: v for k, v in states[0].items() if k != "plan"})  # (its plan has no audio lane yet)
    with pytest.raises(ValueError, match="2 ranks"):
        bare.audio(rate=8000, max_seconds=0.25, budget=fb.Budget(seconds=0.5, flush_epochs=True))
    for r in (0, 1):
        p = budgeted(clips, 2, r)
        p.load_state_dict(states[r])
        assert rows(p, 1) == [(1, [4 + 2 * r, 5 + 2 * r])]
    # A state from step 0 names no progress: any layout starts it.
    fresh = budgeted(clips, 2, 0).state_dict()
    one = budgeted(clips)
    one.load_state_dict(fresh)
    assert rows(one, 1) == [(0, [0, 1])]


def test_a_budget_state_is_refused_under_other_buckets_or_budget(clips):
    p = budgeted(clips)
    rows(p, 1)
    state = p.state_dict()
    for other in (budgeted(clips, buckets=[0.2, 0.3]), budgeted(clips, seconds=0.75)):
        with pytest.raises(ValueError, match="different plan"):
            other.load_state_dict(state)
    same = budgeted(clips)
    same.load_state_dict(state)
    assert rows(same, 1) == [(1, [2, 3])]
