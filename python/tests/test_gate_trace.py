"""bench/gate/paired.py trace: a trace's spans added up per span name and thread kind over the delivered samples,
and the side-by-side table of two builds, on synthetic traces."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

GATE = Path(__file__).resolve().parents[2] / "bench" / "gate"


@pytest.fixture(scope="module")
def paired() -> Any:
    spec = importlib.util.spec_from_file_location("gate_paired", GATE / "paired.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gate_paired"] = mod
    spec.loader.exec_module(mod)
    return mod


def _event(name: str, tid: int, t0_us: float, dur_us: float) -> dict[str, Any]:
    return {"ph": "X", "name": name, "pid": 1, "tid": tid, "ts": t0_us, "dur": dur_us}


def _synthetic(start_us: float) -> dict[str, Any]:
    """Two threads: a decode thread (`forebay-decode`) and the consumer (unnamed by Rust: `thread`)."""
    return {
        "traceEvents": [
            {
                "ph": "M",
                "name": "thread_name",
                "pid": 1,
                "tid": 7,
                "args": {"name": "forebay-decode"},
            },
            {"ph": "M", "name": "thread_name", "pid": 1, "tid": 9, "args": {"name": "thread"}},
            _event("image.decode.jpeg", 7, start_us + 10, 30),
            _event("image.decode.jpeg", 7, start_us + 50, 50),
            _event("python.wait", 9, start_us + 0, 100),
            _event("join.wait", 9, start_us + 200, 20),
        ]
    }


def test_aggregate_sums_each_span_per_thread_kind_over_the_delivered_samples(paired: Any) -> None:
    start_ns = 1_000_000_000
    trace = _synthetic(start_ns / 1e3)
    batches = [(start_ns + 150_000, 4), (start_ns + 300_000, 4)]
    got = paired.aggregate(trace, start_ns, batches)
    assert got["samples"] == 8 and got["batches"] == 2 and not got["truncated"]
    assert got["spans"]["image.decode.jpeg"] == {
        "forebay-decode": {"count": 2, "total_ns": pytest.approx(80_000)}
    }
    assert got["spans"]["python.wait"] == {
        "python": {"count": 1, "total_ns": pytest.approx(100_000)}
    }
    assert got["spans"]["join.wait"]["python"]["count"] == 1
    # (spans dropped over the cap: the window ends with the last recorded span, at 220 us; the second batch is out)
    cut = paired.aggregate(trace, start_ns, batches, dropped=5)
    assert cut["truncated"] and cut["samples"] == 4 and cut["batches"] == 1
    assert cut["seconds"] == pytest.approx(220e-6)


def test_thread_kinds_drop_the_thread_number(paired: Any) -> None:
    assert paired.thread_kind("forebay-decode-3") == "forebay-decode"
    assert paired.thread_kind("tokio-rt-worker") == "tokio-rt-worker"
    assert paired.thread_kind("thread") == "python"


def test_the_table_sorts_by_the_change_per_sample_and_names_spans_of_one_build(paired: Any) -> None:
    def side(spans: dict[str, float]) -> dict[str, Any]:
        return {
            "samples": 10,
            "batches": 2,
            "seconds": 1.0,
            "truncated": False,
            "dropped": 0,
            "spans": {n: {"python": {"count": 2, "total_ns": ns}} for n, ns in spans.items()},
        }

    result = {
        "w": {
            "baseline": side({"a": 1000.0, "b": 5000.0, "old": 100.0}),
            "candidate": side({"a": 4000.0, "b": 4000.0, "join.wait": 300.0}),
        }
    }
    lines = paired.trace_table(result).splitlines()
    assert [ln.split()[0] for ln in lines[2:4]] == ["a", "b"]  # (a: +0.3 us per sample; b: -0.1)
    assert lines[2].split()[2:5] == ["0.100", "0.400", "+0.300"]
    assert any(ln.split()[0] == "old" and "only in the baseline" in ln for ln in lines)
    assert any(ln.split()[0] == "join.wait" and "only in the candidate" in ln for ln in lines)
