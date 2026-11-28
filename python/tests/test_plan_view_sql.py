"""The plan view's SQL tables hold every column, uint64 ones (per-sample seeds) included. CPU only."""
import numpy as np
import pytest

pytest.importorskip("pyarrow")

import forebay as fb  # noqa: E402
from forebay.tools.index_files import File, index_table  # noqa: E402


def test_python_lane_plan_view_sql(tmp_path):
    rows = []
    for i in range(16):
        p = tmp_path / f"{i}.bin"
        p.write_bytes(bytes([i]) * 4)
        rows.append({"blob": str(p), "label": i % 2})
    index_table(str(tmp_path / "ds"), rows, files={"blob": File()})
    view = fb.Pipeline(fb.Plan(fb.Dataset(str(tmp_path / "ds")), batch=4, seed=0)).python(lambda s: s).plan_view(steps=4)
    got = view.sql("SELECT seed FROM samples")
    seeds = np.asarray(view.samples["seed"], np.uint64)
    assert seeds.max() > np.iinfo(np.int64).max  # (the case: seeds use all 64 bits)
    assert np.array_equal(np.asarray([r["seed"] for r in got], np.int64).astype(np.uint64), seeds)
