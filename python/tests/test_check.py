"""Spec checks of Pipeline.check() on a stub pipeline (no dataset)."""
from dataclasses import dataclass, field

import numpy as np

from forebay import Window
from forebay.check import _rule_share, _spec_checks
from forebay.spec import Distinct, Homogeneous, PerBatch


@dataclass
class _Src:
    uri: str = "/data/x"


@dataclass
class _Plan:
    batch: int = 8
    rank: tuple = (1, 0)
    window: object = None
    rule: object = "none"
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
    assert "Distinct cannot hold" in titles(_spec_checks(_Pipe(_Plan(rule=Distinct("g")), [1.0] * n, g2)))
    # Homogeneous groups smaller than a batch; PerBatch groups below k.
    small = [i // 4 for i in range(n)]
    assert "Homogeneous leftovers" in titles(_spec_checks(_Pipe(_Plan(rule=Homogeneous("g")), [1.0] * n, small)))
    one = list(range(n))
    assert "PerBatch groups below k" in titles(_spec_checks(_Pipe(_Plan(rule=PerBatch("g", k=4)), [1.0] * n, one)))
    assert "PerBatch k does not divide the batch" in titles(
        _spec_checks(_Pipe(_Plan(batch=6, rule=PerBatch("g", k=4)), [1.0] * n, groups)))
    # Oversampling without a window; weights above the reuse budget with one.
    w = [1.0] * (n - 1) + [8.0]
    assert "oversampling costs reads" in titles(_spec_checks(_Pipe(_Plan(), w)))
    assert "weights above the reuse budget" in titles(_spec_checks(_Pipe(_Plan(window=Window(reuse=4)), w)))
    assert "window holds few blocks" in titles(_spec_checks(_Pipe(_Plan(window=Window(pool_mb=32, block_mb=32)))))
    assert "batch not divisible" in titles(_spec_checks(_Pipe(_Plan(batch=10, rank=(4, 0)))))


def test_rule_share():
    groups = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    sm = {"step": np.array([0, 0, 0, 0, 1, 1, 1, 1]), "unit": np.array([0, 2, 4, 6, 0, 1, 2, 3])}
    assert _rule_share(Distinct("g"), groups, sm, "unit") == 0.5
    assert _rule_share(PerBatch("g", k=2), groups, sm, "unit") == 0.5
    assert _rule_share(Homogeneous("g"), groups, sm, "unit") == 0.0


def test_pareto():
    from forebay.tradeoffs import _pareto

    rows = [{"samples_per_s": 100.0, "gets_per_sample": 1.0, "diversity": 1.0},   # most diverse
            {"samples_per_s": 500.0, "gets_per_sample": 0.1, "diversity": 0.5},   # fastest, cheapest
            {"samples_per_s": 400.0, "gets_per_sample": 0.2, "diversity": 0.4},   # dominated by row 1
            {"samples_per_s": 500.0, "gets_per_sample": 0.1, "diversity": None}]  # dominated by row 1
    _pareto(rows)
    assert [r["pareto"] for r in rows] == [True, True, False, False]
