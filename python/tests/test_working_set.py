"""Plan(rows=) and the cached working set: an explicit selection, reused without loading
attributes."""

import os
import time

import numpy as np
import pytest

import forebay
from forebay import _working


def _ds(tmp_path, labels, name="ds"):
    paths = []
    for i in range(len(labels)):
        p = tmp_path / f"{name}-{i}.bin"
        p.write_bytes(bytes([i % 256]) * 4)
        paths.append(str(p))
    out = str(tmp_path / name)
    os.makedirs(out, exist_ok=True)
    forebay.index.table(
        out, {"blob": paths, "label": labels}, file_columns={"blob": forebay.index.File()}
    )
    return forebay.Dataset(out)


def _rows(plan, steps=8):
    pipe = forebay.Pipeline(plan, forebay.Python(lambda s: s))
    return sorted(set(np.asarray(pipe.view(steps=steps).samples["row"]).tolist()))


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setattr(_working, "CACHE_DIR", str(tmp_path / "working"))


def test_rows_select_like_where(tmp_path):
    ds = _ds(tmp_path, [i % 4 for i in range(64)])
    want = _rows(forebay.Plan(ds, global_batch_size=8, seed=0, where="label == 2"))
    rows = [i for i in range(64) if i % 4 == 2]
    assert _rows(forebay.Plan(ds, global_batch_size=8, seed=0, rows=rows)) == want == rows
    # A query result with a _row column, combined with where.
    sel = ds.sql("SELECT _row FROM labels WHERE label >= 2")
    got = _rows(
        forebay.Plan(
            ds,
            global_batch_size=8,
            seed=0,
            rows={"_row": [r["_row"] for r in sel]},
            where="label != 3",
        )
    )
    assert got == rows
    with pytest.raises(ValueError, match=r"rows must be in \[0, 64\)"):
        _rows(forebay.Plan(ds, global_batch_size=8, seed=0, rows=[64]))
    with pytest.raises(ValueError, match="excludes every row"):
        _rows(forebay.Plan(ds, global_batch_size=8, seed=0, rows=[1, 5], where="label == 2"))


def test_working_set_is_cached_and_invalidated(tmp_path, monkeypatch):
    ds = _ds(tmp_path, [i % 4 for i in range(64)])
    plan = forebay.Plan(
        ds, global_batch_size=8, seed=0, where="label == 1", weights=forebay.Balance("label")
    )
    first = _rows(plan)
    assert len(os.listdir(_working.CACHE_DIR)) == 1
    calls = []
    real = forebay.Pipeline._attributes

    def spy(self):
        calls.append(1)
        return real(self)

    monkeypatch.setattr(forebay.Pipeline, "_attributes", spy)
    # A hit: no attributes loaded.
    assert _rows(plan) == first and not calls
    # Re-index with other labels: the manifest changed, so the plan compiles again.
    time.sleep(0.01)
    ds2 = _ds(tmp_path, [(i + 1) % 4 for i in range(64)])
    assert ds2.dataset_dir == ds.dataset_dir
    second = _rows(
        forebay.Plan(
            ds2, global_batch_size=8, seed=0, where="label == 1", weights=forebay.Balance("label")
        )
    )
    assert calls and second == [i for i in range(64) if (i + 1) % 4 == 1] != first
    assert len(os.listdir(_working.CACHE_DIR)) == 2
