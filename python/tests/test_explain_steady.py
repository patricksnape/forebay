"""explain() reads the stats from the first batch on (start-up excluded from rates and waits)."""

import collections
import types

import numpy as np
import pytest

import forebay
from forebay.explain import _steady, _Verdict


def _ahead(n):
    """A stand-in pipeline whose map stages run n batches ahead (0: inline)."""
    return types.SimpleNamespace(_prefetch_depth=lambda: n)


def test_steady_excludes_startup():
    st = {
        "steps": 3,
        "samples": 768,
        "t0": 0.0,
        "first": 5.0,
        "first_samples": 256,
        "last": 5.2,
        "waits": collections.deque([5.0, 0.1, 0.1], maxlen=10000),
        "wait_s": 5.2,
        "first_wait": 5.0,
        "lanes": [],
    }
    s = _steady(st)
    assert s["startup"] == 5.0 and s["t0"] == 5.0 and s["samples"] == 512 and s["steps"] == 2
    assert list(s["waits"]) == [0.1, 0.1] and abs(s["wait_s"] - 0.2) < 1e-9
    # The pipeline's own stats are untouched.
    assert st["t0"] == 0.0


def test_steady_single_batch_unchanged():
    st = {
        "steps": 1,
        "samples": 256,
        "t0": 0.0,
        "first": 5.0,
        "first_samples": 256,
        "last": 5.0,
        "waits": [5.0],
        "wait_s": 5.0,
        "first_wait": 5.0,
        "lanes": [],
    }
    assert _steady(st) is st


def test_map_note_reports_stage_share():
    from forebay.explain import Report, _map_note

    st = {
        "steps": 50,
        "samples": 300,
        "t0": 0.0,
        "last": 1.0,
        "waits": [0.007] * 50,
        "wait_s": 0.35,
        "map_ns": {"Augment": (40 * 4_000_000, 40)},
        "lanes": [],
    }
    r = Report()
    _map_note(_ahead(0), st, _Verdict.of(st), r)
    assert any("consumer's thread: Augment 4.00 ms" in s for s in r.summary)
    # 4 of a 7 ms wait.
    assert r.findings and "57%" in r.findings[0].title


def test_map_note_makes_no_finding_for_prefetched_stages():
    """Prefetched stages run on a helper thread, outside the loop's wait: their time is reported,
    not blamed."""
    from forebay.explain import Report, _map_note

    st = {
        "steps": 50,
        "samples": 300,
        "t0": 0.0,
        "last": 1.0,
        "waits": [0.001] * 50,
        "wait_s": 0.05,
        "map_ns": {"Augment": (40 * 4_000_000, 40)},
        "lanes": [],
    }
    r = Report()
    _map_note(_ahead(2), st, _Verdict.of(st), r)
    assert any("helper thread, 2 batches ahead: Augment 4.00 ms" in s for s in r.summary)
    assert not r.findings


def test_map_note_silent_without_stages():
    from forebay.explain import Report, _map_note

    r = Report()
    st = {"steps": 5, "waits": [0.01], "wait_s": 0.05, "t0": 0, "last": 1}
    _map_note(_ahead(0), st, _Verdict.of(st), r)
    assert not r.summary and not r.findings


def test_tensor_item_bytes_reads_pipeline_tensors(tmp_path):
    """explain's tensor report sizes a sample from Pipeline._tensors as forebay.Tensor records it
    (it unpacked 3 fields after a 4th, ragged, was added and failed on every tensor pipeline)."""
    import forebay as fb
    from forebay.explain import tensor_item_bytes

    p = fb.Pipeline(
        fb.Plan(fb.Dataset(str(tmp_path)), global_batch_size=2),
        fb.Tensor("a", dtype=fb.DType.BFLOAT16, shape=(2, 3)),
        fb.Tensor("b", dtype=fb.DType.FLOAT32, shape=(4,)),
    )
    assert tensor_item_bytes(p._tensors) == 2 * 3 * 2 + 4 * 4


def test_io_queue_parses_scheduler_line():
    from forebay.explain import io_queue

    q = io_queue(
        "704 reads (704 parts, 2944.0 MB), limit 32 (in flight 2, queued 0), "
        "latency p50 63.5 / p99 237.6 ms, ttfb p50 51.2 / p99 77.8 ms (base 25.2)"
    )
    assert (q["limit"], q["in_flight"], q["queued"], q["p50"], q["base"]) == (32, 2, 0, 63.5, 25.2)
    assert io_queue("")["limit"] is None and io_queue("")["queued"] == 0


@pytest.fixture(scope="module")
def token_pipe(tmp_path_factory):
    root = tmp_path_factory.mktemp("tok")
    np.save(root / "ids.npy", np.arange(5000, dtype=np.int32))
    text = forebay.index.tokens(str(root / "text"), str(root / "ids.npy"))
    plan = forebay.Plan(
        text.dataset,
        global_batch_size=8,
        shuffle=forebay.Shuffle.NONE,
        units=forebay.TokenWindows(64),
    )
    return forebay.Pipeline(plan, forebay.Tokens()).to_numpy()


@pytest.mark.parametrize("steps", [10_000, 100_000])
def test_the_wait_share_is_over_the_whole_run_past_the_recent_window(token_pipe, steps):
    """5 ms waits in 10 ms steps: half the time waited, at the window's size and ten times past it,
    in the text and the structured report alike. The recent-wait window (10,000) holds only
    percentiles."""
    it = token_pipe.steps()
    next(it)
    it.close()
    st = token_pipe._state["stats"]
    # The first batch: start-up, left out of the steady state.
    n = steps + 1
    st.update(
        t0=0.0,
        first=0.01,
        first_wait=0.01,
        last=n * 0.01,
        first_samples=8,
        steps=n,
        samples=n * 8,
        waits=collections.deque([0.005] * 10_000, maxlen=10_000),
        wait_s=0.01 + steps * 0.005,
    )
    report = token_pipe.explain(print_report=False)
    assert report.loader_bound is True
    assert any("waited 50%" in line for line in report.summary), report.summary
    assert "verdict: loader-bound" in report.text()
    assert report.as_dict()["loader_bound"] is True
    stats = token_pipe.stats()
    assert abs(stats["wait_ms_mean"] - 5.0) < 0.01
