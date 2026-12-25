"""A batch rule no batch can satisfy fails at planning under RulePolicy.STRICT (and warns
otherwise), instead of planning empty batches. CPU only (plan view)."""

import pytest

pytest.importorskip("pyarrow")

import forebay as fb  # noqa: E402


@pytest.fixture()
def ds(tmp_path):
    rows = []
    for i in range(80):
        p = tmp_path / f"{i:03d}.bin"
        p.write_bytes(bytes([i % 256]) * 8)
        rows.append({"blob": str(p), "label": i % 4, "group": i % 20})
    fb.index.table(str(tmp_path / "ds"), rows, file_columns={"blob": fb.index.File()})
    return str(tmp_path / "ds")


def _view(ds, batch, policy):
    plan = fb.Plan(
        fb.Dataset(ds),
        global_batch_size=batch,
        seed=0,
        shuffle=fb.StorageWindow(),
        batching=fb.Distinct("group", policy=policy),
    )
    return fb.Pipeline(plan, fb.Python(lambda s: s)).view(steps=2)


def test_infeasible_strict_rule_raises(ds):
    with pytest.raises(
        ValueError, match="needs 24 distinct values per batch of 24, but the kept rows have 20"
    ):
        _view(ds, 24, fb.RulePolicy.STRICT)


def test_infeasible_relaxed_rule_warns(ds):
    with pytest.warns(UserWarning, match="batches will break the rule"):
        _view(ds, 24, fb.RulePolicy.RELAX)


def test_feasible_rule_is_quiet(ds):
    _view(ds, 16, fb.RulePolicy.STRICT)


def test_infeasible_rule_over_labels_raises(ds):
    plan = fb.Plan(
        fb.Dataset(ds),
        global_batch_size=8,
        seed=0,
        shuffle=fb.StorageWindow(),
        batching=fb.Distinct(policy=fb.RulePolicy.STRICT),
    )
    with pytest.raises(
        ValueError, match="needs 8 distinct values per batch of 8, but the kept rows have 4"
    ):
        fb.Pipeline(plan, fb.Python(lambda s: s)).view(steps=2)
