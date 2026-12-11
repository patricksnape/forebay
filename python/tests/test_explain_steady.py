"""explain() reads the stats from the first batch on (start-up excluded from rates and waits)."""
import collections
from forebay.explain import _steady


def test_steady_excludes_startup():
    st = {"steps": 3, "samples": 768, "t0": 0.0, "first": 5.0, "first_samples": 256, "last": 5.2,
          "waits": collections.deque([5.0, 0.1, 0.1], maxlen=10000), "lanes": []}
    s = _steady(st)
    assert s["startup"] == 5.0 and s["t0"] == 5.0 and s["samples"] == 512 and s["steps"] == 2
    assert list(s["waits"]) == [0.1, 0.1]
    assert st["t0"] == 0.0  # (the pipeline's own stats are untouched)


def test_steady_single_batch_unchanged():
    st = {"steps": 1, "samples": 256, "t0": 0.0, "first": 5.0, "first_samples": 256, "last": 5.0,
          "waits": [5.0], "lanes": []}
    assert _steady(st) is st


def test_map_note_reports_stage_share():
    from forebay.explain import Report, _map_note

    st = {"steps": 50, "samples": 300, "t0": 0.0, "last": 1.0, "waits": [0.007] * 50,
          "map_ns": {"Augment": (40 * 4_000_000, 40)}, "lanes": []}
    r = Report()
    _map_note(st, r)
    assert any("Augment 4.00 ms" in s for s in r.summary)
    assert r.findings and "57%" in r.findings[0].title  # 4 of a 7 ms wait


def test_map_note_silent_without_stages():
    from forebay.explain import Report, _map_note

    r = Report()
    _map_note({"steps": 5, "waits": [0.01], "t0": 0, "last": 1}, r)
    assert not r.summary and not r.findings


def test_tensor_item_bytes_reads_pipeline_tensors(tmp_path):
    """explain's tensor report sizes a sample from Pipeline._tensors as .tensor() records it (it
    unpacked 3 fields after a 4th, ragged, was added and failed on every tensor pipeline)."""
    import forebay as fb
    from forebay.explain import tensor_item_bytes

    p = (fb.Pipeline(fb.Plan(fb.Dataset(str(tmp_path)), global_batch_size=2)).tensor("a", fb.DType.BFLOAT16, (2, 3))
         .tensor("b", fb.DType.FLOAT32, (4,)))
    assert tensor_item_bytes(p._tensors) == 2 * 3 * 2 + 4 * 4


def test_io_queue_parses_scheduler_line():
    from forebay.explain import io_queue

    q = io_queue("704 reads (704 parts, 2944.0 MB), limit 32 (in flight 2, queued 0), latency p50 63.5 / p99 237.6 ms, "
                 "ttfb p50 51.2 / p99 77.8 ms (base 25.2)")
    assert (q["limit"], q["in_flight"], q["queued"], q["p50"], q["base"]) == (32, 2, 0, 63.5, 25.2)
    assert io_queue("")["limit"] is None and io_queue("")["queued"] == 0
