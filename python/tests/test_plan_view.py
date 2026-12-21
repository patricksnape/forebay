import numpy as np

import forebay as fb
from forebay.plan_view import PlanView


def view(gets_per_step, step_ms=None, remote=True):
    steps = 10
    samples = {
        "step": np.repeat(np.arange(steps), 4),
        "slot": np.tile(np.arange(4), steps),
        "position": np.arange(40),
        "epoch": np.zeros(40, int),
        "unit": np.arange(40),
        "row": np.arange(40),
        "rows": np.ones(40, int),
        "label": np.arange(40) % 3,
        "bytes": np.full(40, 1000),
    }
    st = {
        "step": np.arange(steps),
        "group": np.arange(steps),
        "samples": np.full(steps, 4),
        "reads": np.full(steps, 4),
        "bytes": np.full(steps, 4000),
        "gets": np.full(steps, float(gets_per_step)),
        "fetched": np.full(steps, 4000.0),
    }
    ceiling = {"step_ms": step_ms} if step_ms else None
    return PlanView(
        samples,
        st,
        dataset_dir="s3://b/d" if remote else "/d",
        batch=4,
        shuffle=fb.Shuffle.GLOBAL,
        epoch_samples=40,
        ceiling=ceiling,
    )


def test_summary():
    s = view(4).summary()
    assert s["samples"] == 40 and s["labels"] == 3
    assert s["gets_per_sample"] == 1.0 and abs(s["mb_per_get"] - 0.001) < 1e-12


def test_estimate_binding_stage():
    # 4 GETs over 2 streams at 10 ms = 20 ms of IO per step; training 5 ms: IO binds.
    e = view(4, step_ms=5).estimate(latency_ms=10, concurrency=2, bandwidth_gbps=1000)
    assert e["binding"] == "io" and abs(e["samples_per_s"] - 4 / 0.020) < 1
    # Fewer GETs: training binds, and the rate is the ceiling's.
    e = view(0.1, step_ms=5).estimate(latency_ms=10, concurrency=2, bandwidth_gbps=1000)
    assert e["binding"] == "train" and abs(e["samples_per_s"] - 4 / 0.005) < 1


def test_sql_and_parquet(tmp_path):
    from forebay import sql

    v = view(4, step_ms=5)
    rows = v.sql("SELECT label, COUNT(*) AS n FROM samples GROUP BY label ORDER BY label")
    assert rows == [{"label": 0, "n": 14}, {"label": 1, "n": 13}, {"label": 2, "n": 13}]
    assert v.sql("SELECT SUM(gets) AS g FROM steps")[0]["g"] == 40.0
    assert v.sql("SELECT COUNT(*) AS n FROM samples WHERE label = ?", 1) == [{"n": 13}]
    path = v.save(
        str(tmp_path / "plan"),
        estimate=v.estimate(latency_ms=10, concurrency=2, bandwidth_gbps=1000),
    )
    pq = {t: [f"{path}/{t}.parquet"] for t in ("samples", "estimate", "meta")}
    assert sql.query("SELECT COUNT(*) AS n FROM estimate", {}, parquet=pq) == [{"n": 10}]
    (meta,) = sql.query("SELECT kind, estimate_binding AS b FROM meta", {}, parquet=pq)
    assert meta == {"kind": "image", "b": "io"}
    # Replaces the tables.
    v.save(path)
    assert sql.query("SELECT COUNT(*) AS n FROM samples", {}, parquet=pq) == [{"n": 40}]


def test_duration_edges():
    from forebay.explain import _duration_edges

    d = np.linspace(1.0, 17.0, 1000)
    e = _duration_edges(d, k=4)
    assert e == (5.0, 9.0, 13.0)
    assert _duration_edges(d[:5], k=4) is None
