"""The sampling spec: which rows (where), how often (weights), and what a batch may hold (rules),
over any attribute (annotations or the dataset's own columns). Everything compiles to per-row
arrays the deterministic planner consumes: expected uses per epoch (0 = excluded) and group codes.

    plan = fb.Plan(ds, batch=256,
        where="split == 'train' and quality > 0.3",
        weights=fb.Balance("subject") * fb.Mixture("source", repeat={"internal": 3}),
        rule=fb.Distinct("video"))

Weight terms multiply. Their semantics are explicit:
- Balance(attr, alpha=0): group g's share of uses ~ n_g ** alpha (0: every group equal; 1: as
  stored; 0.5: temperature sampling). Tags (several per row): the rarest of a row's tags counts.
- Mixture(attr, proportion= | repeat= | count=): exactly one. proportion: shares of the epoch per
  group (normalised; groups not named keep their natural share of the rest). repeat: expected uses
  of each row of a group per epoch (unnamed groups: 1). count: uses per epoch for the whole group.
- RepeatFactor(attr, thresh): LVIS repeat factors, r = max(1, sqrt(thresh / f)) with f the share of
  rows having the value; a row takes the largest over its tags.
- Weight(attr): a numeric column used as each row's weight.
Epoch size: `epoch_size` if given, else fixed by count / repeat terms, else the rows that pass
`where` (so relative terms only redistribute uses).
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------------------------
# where: a safe expression over attributes (comparisons, and / or / not, in, arithmetic).

_ALLOWED = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.Compare,
            ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Name, ast.Load,
            ast.Constant, ast.List, ast.Tuple, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod,
            ast.FloorDiv, ast.Call)
_FUNCS = {"abs": np.abs, "isnan": np.isnan}


def where_mask(expr: str, attrs) -> np.ndarray:
    """Rows satisfying `expr`. Names are attributes; categories compare by their names
    (subject == 'S01') or codes; `x in ['a', 'b']`; abs(), isnan()."""
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise ValueError(f"where: {type(node).__name__} is not allowed in {expr!r}")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in _FUNCS):
            raise ValueError(f"where: only {sorted(_FUNCS)} may be called")

    def cat_value(name, v):
        names = attrs.names.get(name)
        if names is None or attrs.kinds.get(name) not in ("category", "tags"):
            return v
        if isinstance(v, (list, tuple)):
            return [cat_value(name, x) for x in v]
        try:
            return names.index(v)
        except ValueError:
            # Names may be ints written as strings or vice versa.
            for i, n in enumerate(names):
                if str(n) == str(v):
                    return i
            return -2  # matches nothing

    def ev(node, ctx=None):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.BoolOp):
            vs = [np.asarray(ev(v), bool) for v in node.values]
            out = vs[0]
            for v in vs[1:]:
                out = (out & v) if isinstance(node.op, ast.And) else (out | v)
            return out
        if isinstance(node, ast.UnaryOp):
            v = ev(node.operand)
            return ~np.asarray(v, bool) if isinstance(node.op, ast.Not) else -v
        if isinstance(node, ast.Name):
            if node.id not in attrs:
                raise ValueError(f"where: unknown attribute {node.id!r} (have {sorted(attrs.keys())})")
            return attrs[node.id]
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, (ast.List, ast.Tuple)):
            return [ev(e) for e in node.elts]
        if isinstance(node, ast.Call):
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        if isinstance(node, ast.BinOp):
            a, b = ev(node.left), ev(node.right)
            op = node.op
            return {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide,
                    ast.Mod: np.mod, ast.FloorDiv: np.floor_divide}[type(op)](a, b)
        if isinstance(node, ast.Compare):
            left = node.left
            out = None
            for op, comp in zip(node.ops, node.comparators):
                a = ev(left)
                b = ev(comp)
                # Category names on either side.
                if isinstance(left, ast.Name):
                    b = cat_value(left.id, b)
                if isinstance(comp, ast.Name):
                    a = cat_value(comp.id, a)
                kind = attrs.kinds.get(left.id) if isinstance(left, ast.Name) else None
                rkind = attrs.kinds.get(comp.id) if isinstance(comp, ast.Name) else None
                if isinstance(op, (ast.In, ast.NotIn)) and rkind == "tags":
                    # 'rare' in tags: the row has that tag.
                    want = set(a if isinstance(a, list) else [a])
                    r = np.array([bool(want & set(x.tolist())) for x in b])
                    r = ~r if isinstance(op, ast.NotIn) else r
                elif isinstance(op, (ast.In, ast.NotIn)):
                    if kind == "tags":
                        bs = set(b if isinstance(b, list) else [b])
                        r = np.array([bool(bs & set(x.tolist())) for x in a])
                    else:
                        r = np.isin(a, b)
                    r = ~r if isinstance(op, ast.NotIn) else r
                elif kind == "tags" and isinstance(op, (ast.Eq, ast.NotEq)):
                    r = np.array([b in set(x.tolist()) for x in a])
                    r = ~r if isinstance(op, ast.NotEq) else r
                else:
                    f = {ast.Eq: np.equal, ast.NotEq: np.not_equal, ast.Lt: np.less, ast.LtE: np.less_equal,
                         ast.Gt: np.greater, ast.GtE: np.greater_equal}[type(op)]
                    r = f(a, b)
                out = r if out is None else (out & r)
                left = comp
            return out
        raise ValueError(f"where: cannot evaluate {ast.dump(node)}")

    m = np.asarray(ev(tree), bool)
    if m.shape == ():
        m = np.full(attrs.rows, bool(m))
    return m


# ---------------------------------------------------------------------------------------------
# weights


def _groups(attrs, attr):
    """(per-row group code, per-row list of codes for tags, names) of `attr`."""
    if attr not in attrs:
        raise ValueError(f"unknown attribute {attr!r} (have {sorted(attrs.keys())})")
    kind = attrs.kinds.get(attr)
    v = attrs[attr]
    if kind == "tags":
        return None, v, attrs.names.get(attr)
    if kind == "numeric":
        a = np.asarray(v, float)
        if np.isfinite(a).all() and (a == np.round(a)).all():
            uniq, inv = np.unique(a, return_inverse=True)  # integer values group by value
            return inv.astype(np.int64), None, [int(x) for x in uniq]
        raise ValueError(f"{attr!r} is numeric with fractions: group by a category (or bucket it with derive)")
    return np.asarray(v), None, attrs.names.get(attr)


def _code_of(attrs, attr, name):
    names = attrs.names.get(attr) or []
    for i, n in enumerate(names):
        if n == name or str(n) == str(name):
            return i
    raise ValueError(f"{attr!r} has no value {name!r}")


class Term:
    """A weight term; terms multiply (a * b)."""

    absolute = False  # fixes uses per epoch (count / repeat) rather than redistributing them

    def __mul__(self, other):
        return Product([self, other])

    def factors(self, attrs, mask) -> np.ndarray:
        raise NotImplementedError


@dataclass
class Product(Term):
    terms: list

    def __mul__(self, other):
        return Product(self.terms + ([*other.terms] if isinstance(other, Product) else [other]))

    @property
    def absolute(self):
        return any(t.absolute for t in self.terms)

    def factors(self, attrs, mask):
        out = np.ones(attrs.rows)
        for t in self.terms:
            out *= t.factors(attrs, mask)
        return out


@dataclass
class Balance(Term):
    attr: str
    alpha: float = 0.0

    def factors(self, attrs, mask):
        g, tags, _ = _groups(attrs, self.attr)
        if g is not None:
            n = np.bincount(g[mask & (g >= 0)], minlength=max(int(g.max()) + 1, 1)).astype(float)
            ng = np.where(g >= 0, n[np.clip(g, 0, None)], 1.0)
        else:
            cnt: dict = {}
            for x, m in zip(tags, mask):
                if m:
                    for t in x.tolist():
                        cnt[t] = cnt.get(t, 0) + 1
            ng = np.array([min((cnt.get(t, 1) for t in x.tolist()), default=1) for x in tags], float)
        return np.power(np.maximum(ng, 1.0), self.alpha - 1.0)


@dataclass
class Mixture(Term):
    attr: str
    proportion: dict | None = None
    repeat: dict | None = None
    count: dict | None = None

    def __post_init__(self):
        if sum(x is not None for x in (self.proportion, self.repeat, self.count)) != 1:
            raise ValueError("Mixture: give exactly one of proportion=, repeat=, count=")

    @property
    def absolute(self):
        return self.proportion is None

    def factors(self, attrs, mask):
        g, tags, _ = _groups(attrs, self.attr)
        if g is None:
            raise ValueError("Mixture over tags is ambiguous: mix over a category")
        n = np.bincount(g[mask & (g >= 0)], minlength=max(int(g.max()) + 1, 1)).astype(float)
        out = np.ones(attrs.rows)
        if self.repeat is not None:
            for name, r in self.repeat.items():
                out[g == _code_of(attrs, self.attr, name)] = float(r)
            return out
        if self.count is not None:
            for name, c in self.count.items():
                code = _code_of(attrs, self.attr, name)
                out[g == code] = float(c) / max(n[code], 1.0)
            return out
        # proportion: named groups get their share of the (mask) total; the rest keep their
        # natural shares of what remains.
        total = n.sum()
        named = {_code_of(attrs, self.attr, k): float(v) for k, v in self.proportion.items()}
        s = sum(named.values())
        if s > 1 + 1e-9:
            named = {k: v / s for k, v in named.items()}
            s = 1.0
        rest = total - sum(n[k] for k in named)
        for code in range(len(n)):
            sel = g == code
            if code in named:
                out[sel] = named[code] * total / max(n[code], 1.0)
            else:
                out[sel] = (1 - s) * total / max(rest, 1.0)
        return out


@dataclass
class RepeatFactor(Term):
    attr: str
    thresh: float = 0.001

    def factors(self, attrs, mask):
        g, tags, _ = _groups(attrs, self.attr)
        rows = int(mask.sum()) or 1
        if g is not None:
            f = np.bincount(g[mask & (g >= 0)], minlength=max(int(g.max()) + 1, 1)) / rows
            r = np.maximum(1.0, np.sqrt(self.thresh / np.maximum(f, 1e-12)))
            return np.where(g >= 0, r[np.clip(g, 0, None)], 1.0)
        cnt: dict = {}
        for x, m in zip(tags, mask):
            if m:
                for t in set(x.tolist()):
                    cnt[t] = cnt.get(t, 0) + 1
        def rf(t):
            return max(1.0, (self.thresh / max(cnt.get(t, 0) / rows, 1e-12)) ** 0.5)
        return np.array([max((rf(t) for t in x.tolist()), default=1.0) for x in tags])


@dataclass
class Weight(Term):
    attr: str

    def factors(self, attrs, mask):
        if attrs.kinds.get(self.attr) != "numeric":
            raise ValueError(f"Weight({self.attr!r}) needs a numeric attribute")
        w = np.nan_to_num(np.asarray(attrs[self.attr], float), nan=0.0)
        if (w < 0).any():
            raise ValueError(f"Weight({self.attr!r}) has negative values")
        return w


def compile_weights(attrs, where: str | None, weights: Term | None, epoch_size: float | None = None) -> np.ndarray:
    """Expected uses per epoch of every row (0 = excluded)."""
    mask = where_mask(where, attrs) if where else np.ones(attrs.rows, bool)
    if not mask.any():
        raise ValueError(f"where={where!r} excludes every row")
    w = weights.factors(attrs, mask) if weights is not None else np.ones(attrs.rows)
    w = np.where(mask, w, 0.0)
    if epoch_size is not None:
        w *= epoch_size / w.sum()
    elif weights is None or not weights.absolute:
        w *= mask.sum() / w.sum()
    return w


# ---------------------------------------------------------------------------------------------
# rules


@dataclass
class Rule:
    attr: str
    policy: str = "carry"
    kind: str = field(default="", init=False)
    k: int = field(default=0, init=False)

    def spec(self) -> str:
        return self.kind if not self.k else f"{self.kind}:{self.k}"


@dataclass
class Distinct(Rule):
    """At most one row per value of `attr` in a batch (e.g. one clip per video)."""

    def __post_init__(self):
        self.kind = "distinct"


@dataclass
class Homogeneous(Rule):
    """Every batch from one value of `attr` (buckets: shape, duration, task)."""

    def __post_init__(self):
        self.kind = "homogeneous"


@dataclass
class PerBatch(Rule):
    """`batch / k` values of `attr` with `k` rows each (P x K for metric learning)."""

    k_: int = 4

    def __init__(self, attr: str, k: int = 4, policy: str = "carry"):
        self.attr, self.policy, self.k_ = attr, policy, k
        self.kind, self.k = "perbatch", k


def rule_groups(attrs, rule: Rule) -> np.ndarray:
    """Group code per row for a rule (tags: the row's first tag)."""
    g, tags, _ = _groups(attrs, rule.attr)
    if g is None:
        g = np.array([int(x[0]) if len(x) else -1 for x in tags], np.int64)
    g = np.asarray(g, np.int64)
    # Missing values form their own group.
    return np.where(g < 0, g.max() + 1 if len(g) else 0, g).astype(np.uint32)
