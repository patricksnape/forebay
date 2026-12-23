"""Spec checks of Pipeline.check() on a stub pipeline (no dataset)."""

from dataclasses import dataclass, field

import numpy as np
import pytest

import forebay as fb
from forebay import StorageWindow
from forebay.check import _rule_share, _spec_checks
from forebay.spec import Distinct, Homogeneous, PerBatch


@dataclass
class _Src:
    uri: str = "/data/x"


@dataclass
class _Plan:
    global_batch_size: int = 8
    world_size: int = 1
    rank: int = 0
    window: object = None
    rule: object = "none"
    dataset: object = None
    where: str | None = None
    source: _Src = field(default_factory=_Src)


class _Pipe:
    _patches = None
    _video = None

    def __init__(self, plan, weights=None, groups=None):
        self.plan, self.w, self.g = plan, weights, groups

    def _spec(self):
        r = self.plan.rule
        return self.w, getattr(r, "kind", "none"), getattr(r, "policy", "carry"), self.g


def titles(issues):
    return {i.title for i in issues}


def test_spec_checks():
    n = 400
    groups = (np.arange(n) % 50).tolist()
    ok = _Pipe(_Plan(rule=Distinct("g")), [1.0] * n, groups)
    assert not [i for i in _spec_checks(ok) if i.severity != "info"]
    # Distinct with a dominant value: more uses than steps.
    g2 = [0] * 200 + groups[200:]
    assert "Distinct cannot hold" in titles(
        _spec_checks(_Pipe(_Plan(rule=Distinct("g")), [1.0] * n, g2))
    )
    # Homogeneous groups smaller than a batch; PerBatch groups below k.
    small = [i // 4 for i in range(n)]
    assert "Homogeneous leftovers" in titles(
        _spec_checks(_Pipe(_Plan(rule=Homogeneous("g")), [1.0] * n, small))
    )
    one = list(range(n))
    assert "PerBatch groups below k" in titles(
        _spec_checks(_Pipe(_Plan(rule=PerBatch("g", k=4)), [1.0] * n, one))
    )
    assert "PerBatch k does not divide the batch" in titles(
        _spec_checks(_Pipe(_Plan(global_batch_size=6, rule=PerBatch("g", k=4)), [1.0] * n, groups))
    )
    # Oversampling without a window; weights above the reuse budget with one.
    w = [1.0] * (n - 1) + [8.0]
    assert "oversampling costs reads" in titles(_spec_checks(_Pipe(_Plan(), w)))
    assert "weights above the reuse budget" in titles(
        _spec_checks(_Pipe(_Plan(window=StorageWindow(reuse=4)), w))
    )
    assert "window holds few blocks" in titles(
        _spec_checks(_Pipe(_Plan(window=StorageWindow(pool_mb=32, block_mb=32))))
    )
    assert "batch not divisible" in titles(
        _spec_checks(_Pipe(_Plan(global_batch_size=10, world_size=4, rank=0)))
    )


def test_few_rows_are_reported_only_with_a_filter():
    w = [1.0] * 2 + [0.0] * 998
    assert "where keeps almost nothing" in titles(_spec_checks(_Pipe(_Plan(where="a > 1"), w)))
    assert "where keeps almost nothing" not in titles(_spec_checks(_Pipe(_Plan(), w)))


def test_rule_share():
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    sm = {"step": np.array([0, 0, 0, 0, 1, 1, 1, 1]), "unit": np.array([0, 2, 4, 6, 0, 1, 2, 3])}
    assert _rule_share(Distinct("g"), groups, sm, "unit") == 0.5
    assert _rule_share(PerBatch("g", k=2), groups, sm, "unit") == 0.5
    assert _rule_share(Homogeneous("g"), groups, sm, "unit") == 0.0


def test_pareto():
    from forebay.tradeoffs import _pareto

    def row(rate, gets, diversity, spread=1.0):
        return {
            "samples_per_s": rate,
            "gets_per_sample": gets,
            "diversity": diversity,
            "spread": spread,
        }

    # The most diverse, the fastest and cheapest, and two that the second dominates.
    rows = [row(100.0, 1.0, 1.0), row(500.0, 0.1, 0.5), row(400.0, 0.2, 0.4)]
    rows.append(row(500.0, 0.1, None, None))
    _pareto(rows)
    assert [r["pareto"] for r in rows] == [True, True, False, False]
    # Unevenness counts, and a plan whose labels are unknown never passes for a well-mixed one.
    rows = [row(100.0, 1.0, 1.0), row(100.0, 1.0, 1.0, 6.0)]
    _pareto(rows)
    assert [r["pareto"] for r in rows] == [True, False]


def test_check_raises_on_errors_unless_told_not_to():

    from forebay.check import check
    from forebay.errors import CheckFailed
    from forebay.options import Severity

    # Batch not divisible: an error.
    bad = _Pipe(_Plan(global_batch_size=10, world_size=4, rank=0))
    with pytest.raises(CheckFailed) as e:
        check(bad, plan=False)
    assert "batch not divisible" in str(e.value) and e.value.report.errors
    assert check(bad, plan=False, raise_on=None).errors
    # Oversampling without a window: a warning.
    warn = _Pipe(_Plan(), [1.0] * 399 + [8.0])
    assert check(warn, plan=False)
    with pytest.raises(CheckFailed):
        check(warn, plan=False, raise_on=Severity.WARNING)


def test_rule_min_share(tmp_path):
    import os

    from PIL import Image as PI

    import forebay
    from forebay.errors import CheckFailed

    with pytest.raises(ValueError, match="min_share"):
        Distinct(min_share=1.5)
    rng = np.random.default_rng(0)
    paths = []
    for i in range(64):
        p = tmp_path / f"{i}.png"
        PI.fromarray(rng.integers(0, 255, (8, 8, 3), np.uint8)).save(p)
        paths.append(str(p))
    os.makedirs(tmp_path / "ds")
    forebay.index.table(
        str(tmp_path / "ds"),
        {"image": paths, "label": [i % 4 for i in range(64)]},
        file_columns={"image": forebay.index.File()},
    )

    def pipe(rule):
        plan = forebay.Plan(
            forebay.Dataset(str(tmp_path / "ds")),
            global_batch_size=8,
            seed=0,
            rule=rule,
            window=forebay.StorageWindow(reuse=1, pool_mb=8, block_mb=1),
        )
        return forebay.Pipeline(plan, forebay.Image()).transform(
            forebay.RandomResizedCrop(8), forebay.HFlip()
        )

    # 8 distinct labels of 4: never met.
    with pytest.raises(CheckFailed, match="Distinct rule met in"):
        pipe(Distinct()).check()
    # Accepted.
    pipe(Distinct(min_share=0.0)).check()


def test_tuning_for_a_missing_lane_is_reported(tmp_path):
    import os

    from PIL import Image as PI

    import forebay

    rng = np.random.default_rng(0)
    paths = []
    for i in range(8):
        p = tmp_path / f"{i}.png"
        PI.fromarray(rng.integers(0, 255, (8, 8, 3), np.uint8)).save(p)
        paths.append(str(p))
    os.makedirs(tmp_path / "ds")
    forebay.index.table(
        str(tmp_path / "ds"), {"image": paths}, file_columns={"image": forebay.index.File()}
    )
    pipe = fb.Pipeline(
        forebay.Plan(forebay.Dataset(str(tmp_path / "ds")), global_batch_size=4, seed=0),
        forebay.Image(),
    ).transform(forebay.RandomResizedCrop(8), forebay.HFlip())
    wrong = pipe.tuned(forebay.Tuning(video=forebay.tuning.Video(gpu_pool_mb=64)))
    rep = wrong.check(plan=False, raise_on=None)
    assert [i.title for i in rep] == ["tuning.video is ignored"]
    right = pipe.tuned(forebay.Tuning(image=forebay.tuning.Image(gpu_pool_mb=64)))
    assert not right.check(plan=False, raise_on=None)


def test_a_plan_without_world_size_in_a_process_group_is_reported(tmp_path, monkeypatch):
    dist = pytest.importorskip("torch.distributed")
    fb.index.table(str(tmp_path / "ds"), {"value": list(range(8))})
    ds = fb.Dataset(str(tmp_path / "ds"))

    def found(**kw):
        pipe = fb.Pipeline(fb.Plan(ds, global_batch_size=2, **kw), fb.Fields("value"))
        return "every process reads the same samples" in titles(
            pipe.check(plan=False, raise_on=None)
        )

    assert not found()
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda *_: 2)
    assert found()
    assert not found(world_size=1)
    assert not found(world_size=2, rank=1)


def test_no_report_prints_and_print_shows_its_text(tmp_path, capsys):
    from forebay import tuning, writer
    from forebay.gop import GopReport, PerVideoReport
    from forebay.priming import PrimeReport
    from forebay.tradeoffs import Tradeoffs

    schema = {"x": writer.Tensor(np.float32, (2,)), "label": np.int64}
    batch = {"x": np.ones((64, 2), np.float32), "label": np.arange(64) % 4}
    out = writer.write(tmp_path / "ds", schema, [batch])
    pipe = fb.Pipeline(fb.Plan(out.dataset, global_batch_size=8), fb.Fields("label")).to_numpy()
    for _ in pipe.epoch(0):
        pass
    reports = [pipe.check(), pipe.tradeoffs([{}], steps=4), pipe.explain()]
    reports.append(fb.prime(out.dataset, tmp_path / "primed"))
    assert capsys.readouterr().out == ""
    for r in reports:
        assert len(str(r)) > 20 and not hasattr(r, "text")
    for c in (tuning.TuneReport, GopReport, PerVideoReport, PrimeReport, Tradeoffs):
        assert "__str__" in vars(c)
