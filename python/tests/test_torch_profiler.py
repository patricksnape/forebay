"""forebay's spans in torch.profiler's traces."""

import gzip
import json
import subprocess
import sys
import time

import numpy as np
import pytest

import forebay

torch = pytest.importorskip("torch")
from torch.profiler import ProfilerActivity, profile, record_function, schedule  # noqa: E402


def pipeline(tmp_path):
    ds = forebay.index.table(str(tmp_path / "ds"), {"x": np.zeros((256, 4), np.float32)}).dataset
    pipe = forebay.Pipeline(forebay.Plan(ds, global_batch_size=8, seed=0), forebay.Tensor("x"))
    return pipe.map(lambda b: b).to_torch("cpu")


def spans(path):
    opened = gzip.open if str(path).endswith(".gz") else open
    with opened(path, "rt") as f:
        events = json.load(f)["traceEvents"]
    ours = [e for e in events if e.get("pid") == "forebay" and e["ph"] == "X"]
    return ours, [e for e in events if e.get("pid") != "forebay"]


@pytest.mark.parametrize("suffix", ["json", "json.gz"])
def test_the_spans_are_on_the_profilers_clock(tmp_path, suffix):
    path = tmp_path / f"t.{suffix}"
    it = pipeline(tmp_path).steps()
    with forebay.trace():
        next(it)
        time.sleep(0.05)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            for _ in range(5):
                with record_function("mine"):
                    next(it)
                time.sleep(0.01)
        prof.export_chrome_trace(str(path))
        n = forebay.add_to_torch_trace(path)
    it.close()
    ours, theirs = spans(path)
    assert len(ours) == n
    waits = [e for e in ours if e["name"] == "python.wait"]
    mine = [e for e in theirs if e.get("name") == "mine" and e["ph"] == "X"]
    assert len(waits) == len(mine) == 5
    for w, m in zip(waits, mine):
        assert m["ts"] - 500 <= w["ts"] and w["ts"] + w["dur"] <= m["ts"] + m["dur"] + 500
    assert any(e.get("cat") == "cpu_op" or e.get("name") == "forebay.wait" for e in theirs)


def test_the_consumers_waits_are_ranges_of_the_profiler(tmp_path):
    it = pipeline(tmp_path).steps()
    next(it)
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        for _ in range(4):
            next(it)
    next(it)
    it.close()
    counts = {e.key: e.count for e in prof.key_averages()}
    assert counts["forebay.wait"] == 4


def test_a_schedule_adds_each_cycle_its_own_steps(tmp_path):
    added = []

    def save(prof):
        path = tmp_path / f"{len(added)}.json"
        prof.export_chrome_trace(str(path))
        added.append(forebay.add_to_torch_trace(path))

    with (
        forebay.trace(),
        profile(
            activities=[ProfilerActivity.CPU],
            schedule=schedule(wait=3, warmup=1, active=2, repeat=2),
            on_trace_ready=save,
        ) as prof,
    ):
        for step, _ in pipeline(tmp_path).steps():
            time.sleep(0.005)
            prof.step()
            if step == 14:
                break
    assert len(added) == 2
    for i in range(2):
        waits = [e for e in spans(tmp_path / f"{i}.json")[0] if e["name"] == "python.wait"]
        assert 1 <= len(waits) <= 4


def test_wrong_uses_say_what_to_do(tmp_path):
    path = tmp_path / "a.json"
    path.write_text("{}")
    with pytest.raises(RuntimeError, match=r"with forebay\.trace\(\)"):
        forebay.add_to_torch_trace(path)
    with forebay.trace(), pytest.raises(ValueError, match="torch.profiler"):
        forebay.add_to_torch_trace(path)
    assert path.read_text() == "{}"


def test_a_loop_and_its_trace_do_not_import_torch(tmp_path):
    code = """
import sys, numpy as np, forebay
ds = forebay.index.table(sys.argv[1], {"x": np.zeros((64, 4), np.float32)}).dataset
pipe = forebay.Pipeline(forebay.Plan(ds, global_batch_size=8), forebay.Tensor("x")).to_numpy()
with forebay.trace():
    for _ in pipe.epoch(0): pass
assert "torch" not in sys.modules
"""
    r = subprocess.run([sys.executable, "-c", code, str(tmp_path / "d")], capture_output=True)
    assert r.returncode == 0, r.stderr.decode()
