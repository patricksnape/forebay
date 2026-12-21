"""priming.block_plan on a class-clustered corpus.

It picks the block plan with the fewest requests that still mixes."""

import numpy as np
import pytest

import forebay
from forebay import priming, writer


@pytest.fixture(scope="module")
def clustered(tmp_path_factory):
    """512 rows of 256 KB stored by class: 4 classes of 32 MB, so a 16 MB block holds one class."""
    d = str(tmp_path_factory.mktemp("clustered") / "ds")
    rng = np.random.default_rng(0)
    with writer.Writer(d, {"t": writer.Blob(), "label": np.int64}) as w:
        for c in range(4):
            w.write({"t": [rng.bytes(256 << 10) for _ in range(128)], "label": [c] * 128})
    return forebay.Dataset(d)


def test_a_block_plan_that_clusters_classes_is_not_chosen(clustered, monkeypatch):
    monkeypatch.setattr(
        priming, "_mem_available_mb", lambda: 1024
    )  # (pools of up to 64 MB: no pool holds all)
    pipe = forebay.Pipeline(
        forebay.Plan(clustered, global_batch_size=32, seed=0),
        forebay.Tensor("t", dtype=forebay.DType.UINT8, shape=(256 << 10,)),
    )
    got = priming.block_plan(pipe)
    assert got is not None
    window, row = got
    assert row["diversity_min"] >= priming.MIN_DIVERSITY
    # Candidates with fewer requests mix too few classes per batch (large blocks, small pools).
    rows = forebay.tradeoffs.tradeoffs(
        pipe,
        [{"window": forebay.StorageWindow(reuse=1, pool_mb=64, block_mb=16)}],
        steps=200,
        print_report=False,
    )
    assert rows[0]["gets_per_sample"] < row["gets_per_sample"] and rows[0]["diversity_min"] < 0.8
    assert window.block_mb < 16
