"""The plan view's SQL tables hold every column, the 64-bit draw keys included. CPU only."""

import numpy as np
import pytest

pytest.importorskip("pyarrow")

import forebay as fb  # noqa: E402


def test_python_lane_plan_view_sql(tmp_path):
    rows = []
    for i in range(16):
        p = tmp_path / f"{i}.bin"
        p.write_bytes(bytes([i]) * 4)
        rows.append({"blob": str(p), "label": i % 2})
    fb.index.table(str(tmp_path / "ds"), rows, file_columns={"blob": fb.index.File()})
    view = fb.Pipeline(
        fb.Plan(fb.Dataset(str(tmp_path / "ds")), global_batch_size=4, seed=0),
        fb.Python(lambda s: s),
    ).view(steps=4)
    got = view.sql("SELECT draw FROM samples")
    draws = np.asarray(view.samples["draw"], np.int64)
    # The case: draw keys use all 64 bits.
    assert draws.min() < 0
    assert np.array_equal(np.asarray([r["draw"] for r in got], np.int64), draws)
