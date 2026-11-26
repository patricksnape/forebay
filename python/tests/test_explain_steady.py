"""explain() reads the stats from the first batch on (start-up excluded from rates and waits)."""
from forebay.explain import _steady


def test_steady_excludes_startup():
    st = {"steps": 3, "samples": 768, "t0": 0.0, "first": 5.0, "first_samples": 256, "last": 5.2,
          "waits": [5.0, 0.1, 0.1], "lanes": []}
    s = _steady(st)
    assert s["startup"] == 5.0 and s["t0"] == 5.0 and s["samples"] == 512 and s["steps"] == 2
    assert s["waits"] == [0.1, 0.1]
    assert st["t0"] == 0.0  # (the pipeline's own stats are untouched)


def test_steady_single_batch_unchanged():
    st = {"steps": 1, "samples": 256, "t0": 0.0, "first": 5.0, "first_samples": 256, "last": 5.0,
          "waits": [5.0], "lanes": []}
    assert _steady(st) is st
