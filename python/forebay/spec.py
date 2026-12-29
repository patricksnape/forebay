"""The sampling spec: which rows (`where`), how often (weights), and what a batch may hold (rules).

The spec works over any attribute (annotations or the dataset's own columns). Everything compiles to
per-row arrays the deterministic planner consumes: expected uses per epoch (0 = excluded) and group
codes.

```python
plan = forebay.Plan(
    ds,
    global_batch_size=256,
    where="split == 'train' and quality > 0.3",
    weights=forebay.Balance("subject")
    * forebay.Mixture("source", repeat={"internal": 3}),
    batching=forebay.Distinct("video"),
)
```

Weight terms multiply. Their semantics are explicit:

- `Balance(attr, alpha=0)`: group g's share of uses ~ `n_g ** alpha` (0: every group equal; 1: as
  stored; 0.5: temperature sampling). Tags (several per row): the rarest of a row's tags counts.
- `Mixture(attr, proportion= | repeat= | count=)`: exactly one. `proportion`: shares of the epoch
  per group (normalised; groups not named keep their natural share of the rest). `repeat`: expected
  uses of each row of a group per epoch (unnamed groups: 1). `count`: uses per epoch for the whole
  group.
- `RepeatFactor(attr, thresh)`: LVIS repeat factors, `r = max(1, sqrt(thresh / f))` with `f` the
  share of rows having the value; a row takes the largest over its tags.
- `Weight(attr)`: a numeric column used as each row's weight.

Epoch size: `epoch_size` if given, else fixed by count / repeat terms, else the rows that pass
`where` (so relative terms only redistribute uses).
"""

from __future__ import annotations

import ast
import io
import keyword
import tokenize
from collections.abc import KeysView, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from forebay._typing import F64, I64, NDArray
from forebay.options import AttrKind, Multi, RulePolicy, Spread


class AttrsLike(Protocol):
    """Per-row (or per-unit) attributes: `annotations.Attributes` and `UnitAttributes`."""

    @property
    def rows(self) -> int:
        """The number of rows (or units)."""
        ...

    @property
    def kinds(self) -> Mapping[str, AttrKind]:
        """Each attribute's [`AttrKind`][forebay.options.AttrKind]."""
        ...

    @property
    def names(self) -> Mapping[str, list[Any]]:
        """Each category or tags attribute's names, indexed by code."""
        ...

    @property
    def intervals(self) -> Mapping[str, dict[str, Any]]:
        """Each interval annotation set's columns."""
        ...

    @property
    def stored(self) -> Mapping[str, NDArray]:
        """The dataset's own number and bool columns, in the dtypes they were written with."""
        ...

    def __getitem__(self, k: str) -> NDArray: ...

    def __contains__(self, k: object) -> bool: ...

    def keys(self) -> KeysView[str]:
        """The attribute names."""
        ...


# where: a safe expression over attributes (comparisons, and / or / not, in, arithmetic).

_ALLOWED = (
    ast.Expression,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.UnaryOp,
    ast.Not,
    ast.USub,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Mod,
    ast.FloorDiv,
    ast.Call,
)
_FUNCS = {"abs": np.abs, "isnan": np.isnan}


_KEYWORD_NAME = "_forebay_name_"
_OPERATORS = {"and", "or", "not", "in", "is", "True", "False", "None"}


def _parse_where(expr: str) -> ast.Expression:
    """Parse `expr`, in which an attribute may have the name of a Python keyword, such as `class`.

    Raises:
        SyntaxError: It is not an expression."""
    try:
        return ast.parse(expr, mode="eval")
    except SyntaxError as e:
        reserved = set(keyword.kwlist) - _OPERATORS
        try:
            tokens = [
                (t.type, _KEYWORD_NAME + t.string)
                if t.type == tokenize.NAME and t.string in reserved
                else (t.type, t.string)
                for t in tokenize.generate_tokens(io.StringIO(expr).readline)
            ]
            tree = ast.parse(tokenize.untokenize(tokens).strip(), mode="eval")
        except (tokenize.TokenError, SyntaxError):
            raise e from None
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                node.id = node.id.removeprefix(_KEYWORD_NAME)
        return tree


def where_mask(expr: str, attrs: AttrsLike) -> NDArray:
    """Return which rows satisfy a `where` expression.

    The names in the expression are attributes. A category compares by its name, as in
    `subject == 'S01'`, or by its code. Membership is written `x in ['a', 'b']`, and a tag test
    `'rare' in tags`. The expression may use comparisons, `and`, `or`, `not`, `in`, arithmetic,
    `abs()` and `isnan()`. `x != None` keeps the rows whose value is present, and `x == None` those
    where it is missing. A missing number (NaN) fails every other comparison except `!=`. The
    expression is compiled to SQL by `where_sql` and run by DataFusion, Forebay's SQL engine.

    Args:
        expr: The expression.
        attrs: The attributes its names refer to.

    Returns:
        A bool array, one entry per row.

    Raises:
        ValueError: The expression uses a disallowed construct or an unknown attribute.
    """
    from forebay import sql

    cond, used = where_sql(expr, attrs)
    table: dict[str, Any] = {"__row": np.arange(attrs.rows, dtype=np.int64)}
    for c in used:
        v = attrs[c]
        table[c] = list(v) if v.dtype == object else v
    rows = sql.query_table(f'SELECT "__row" FROM t WHERE {cond}', {"t": table})["__row"]
    m = np.zeros(attrs.rows, bool)
    m[np.asarray(rows, np.int64)] = True
    return m


def _ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def check_where(expr: str) -> ast.AST:
    """Parse a `where` expression, whatever attributes the dataset has.

    Args:
        expr: The expression.

    Returns:
        Its syntax tree.

    Raises:
        ValueError: The expression does not parse, or uses a disallowed construct."""
    try:
        tree = _parse_where(expr)
    except SyntaxError as e:
        raise ValueError(
            f"where: {expr!r} is not a Python expression: write `and`, `or`, `==` and `in [...]`, "
            "and `x != None` for the rows where x is not missing"
        ) from e
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise ValueError(f"where: {type(node).__name__} is not allowed in {expr!r}")
        if isinstance(node, ast.Call) and not (
            isinstance(node.func, ast.Name) and node.func.id in _FUNCS
        ):
            raise ValueError(f"where: only {sorted(_FUNCS)} may be called")
    return tree


def where_sql(expr: str, attrs: AttrsLike) -> tuple[str, list[str]]:
    """Compile a `where` expression (`where_mask`) to a SQL condition over the attributes' columns.

    Category and tags names become their codes; tags columns are lists of codes.

    Args:
        expr: The expression.
        attrs: The attributes its names refer to.

    Returns:
        The condition and the attributes it reads.

    Raises:
        ValueError: The expression uses a disallowed construct or an unknown attribute.
    """
    from forebay.sql import literal

    tree = check_where(expr)
    used: list[str] = []

    # A category name or code, or a list of them.
    def cat_value(name: str, v: Any) -> Any:
        names = attrs.names.get(name)
        if names is None or attrs.kinds.get(name) not in (AttrKind.CATEGORY, AttrKind.TAGS):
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
            # A code, or -1 for a missing value.
            if isinstance(v, int) and -1 <= v < len(names):
                return v
            # Matches nothing.
            return -2

    def const(node: ast.AST) -> Any:
        """The Python value of a literal (a constant, a negated number, or a list of them)."""
        if isinstance(node, ast.Constant):
            return node.value
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, (int, float))
        ):
            return -node.operand.value
        if isinstance(node, (ast.List, ast.Tuple)):
            return [const(e) for e in node.elts]
        raise ValueError(
            f"where: expected a literal or a list of literals, got {ast.unparse(node)!r}"
        )

    def is_literal(node: ast.AST) -> bool:
        try:
            const(node)
        except ValueError:
            return False
        return True

    def kind(node: ast.AST) -> AttrKind | None:
        return attrs.kinds.get(node.id) if isinstance(node, ast.Name) else None

    def values(node: ast.AST, other: ast.AST) -> list[Any]:
        """A literal side as a list, category names as codes when the other side is a category."""
        v = const(node)
        if isinstance(other, ast.Name):
            v = cat_value(other.id, v)
        return v if isinstance(v, list) else [v]

    def array(vs: list[Any]) -> str:
        return f"make_array({', '.join(literal(v) for v in vs)})"

    def cond(node: ast.AST) -> str:
        """`node` as a SQL boolean that is never NULL."""
        if isinstance(node, (ast.BoolOp, ast.Compare)) or (
            isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)
        ):
            return ev(node)
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "isnan"
        ):
            return ev(node)
        # (NumPy truth: nonzero and NaN are true.)
        return f"COALESCE(CAST({ev(node)} AS BOOLEAN), TRUE)"

    def ev(node: ast.AST) -> str:
        if isinstance(node, ast.Expression):
            return cond(node.body)
        if isinstance(node, ast.BoolOp):
            joiner = " AND " if isinstance(node.op, ast.And) else " OR "
            return "(" + joiner.join(cond(v) for v in node.values) + ")"
        if isinstance(node, ast.UnaryOp):
            return (
                f"(NOT {cond(node.operand)})"
                if isinstance(node.op, ast.Not)
                else f"(-{ev(node.operand)})"
            )
        if isinstance(node, ast.Name):
            if node.id not in attrs:
                raise ValueError(
                    f"where: unknown attribute {node.id!r} (have {sorted(attrs.keys())})"
                )
            if node.id not in used:
                used.append(node.id)
            return _ident(node.id)
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (str, int, float, bool)) and node.value is not None:
                raise ValueError(f"where: {node.value!r} is not a string, number or bool")
            return literal(node.value)
        if isinstance(node, (ast.List, ast.Tuple)):
            raise ValueError(f"where: a list may only follow `in` ({ast.unparse(node)!r})")
        if isinstance(node, ast.Call):
            # Checked above.
            assert isinstance(node.func, ast.Name)
            args = [ev(a) for a in node.args]
            if len(args) != 1:
                raise ValueError(f"where: {node.func.id}() takes one argument")
            x = args[0]
            return (
                f"abs({x})"
                if node.func.id == "abs"
                else f"({x} IS NULL OR isnan(CAST({x} AS DOUBLE)))"
            )
        if isinstance(node, ast.BinOp):
            a, b = ev(node.left), ev(node.right)
            fa = f"CAST({a} AS DOUBLE)"
            if isinstance(node.op, ast.Div):
                return f"({fa} / {b})"
            if isinstance(node.op, ast.FloorDiv):
                return f"floor({fa} / {b})"
            # NumPy's sign: the divisor's.
            if isinstance(node.op, ast.Mod):
                return f"({a} - {b} * floor({fa} / {b}))"
            ariths: dict[type[ast.operator], str] = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}
            arith = ariths[type(node.op)]
            return f"({a} {arith} {b})"
        if isinstance(node, ast.Compare):
            parts: list[str] = []
            left = node.left
            for op, comp in zip(node.ops, node.comparators):
                parts.append(compare(left, op, comp))
                left = comp
            return parts[0] if len(parts) == 1 else "(" + " AND ".join(parts) + ")"
        raise ValueError(f"where: cannot evaluate {ast.dump(node)}")

    def is_none(node: ast.AST) -> bool:
        return isinstance(node, ast.Constant) and node.value is None

    def missing(node: ast.AST) -> str:
        """Whether `node`'s value is missing: a code below 0, no tags, NaN or null."""
        x = ev(node)
        if kind(node) is AttrKind.CATEGORY:
            return f"COALESCE({x} < 0, TRUE)"
        if kind(node) is AttrKind.TAGS:
            return f"(COALESCE(array_length({x}), 0) = 0)"
        return f"({x} IS NULL OR isnan(CAST({x} AS DOUBLE)))"

    def compare(left: ast.AST, op: ast.cmpop, right: ast.AST) -> str:
        negate = isinstance(op, (ast.NotIn, ast.NotEq, ast.IsNot))
        if is_none(left) or is_none(right):
            if not isinstance(op, (ast.Eq, ast.NotEq, ast.Is, ast.IsNot)):
                raise ValueError(f"where: None only compares with == or != in {expr!r}")
            r = missing(left if is_none(right) else right)
            return f"(NOT {r})" if negate else r
        if isinstance(op, (ast.Is, ast.IsNot)):
            raise ValueError(f"where: `is` only compares with None in {expr!r}; use ==")
        if isinstance(op, (ast.In, ast.NotIn)):
            # 'rare' in tags: the row has that tag.
            if kind(right) is AttrKind.TAGS:
                r = (
                    f"array_has({ev(right)}, {ev(left)})"
                    if not is_literal(left)
                    else f"array_has_any({ev(right)}, {array(values(left, right))})"
                )
            elif kind(left) is AttrKind.TAGS:
                # tags in ['a', 'b']: the row has one of them.
                r = f"array_has_any({ev(left)}, {array(values(right, left))})"
            else:
                vs = values(right, left)
                r = f"({ev(left)} IN ({', '.join(literal(v) for v in vs)}))" if vs else "FALSE"
            r = f"COALESCE({r}, FALSE)"
            return f"(NOT {r})" if negate else r
        if isinstance(op, (ast.Eq, ast.NotEq)) and (
            kind(left) is AttrKind.TAGS or kind(right) is AttrKind.TAGS
        ):
            tags, other = (left, right) if kind(left) is AttrKind.TAGS else (right, left)
            (v,) = values(other, tags)
            r = f"COALESCE(array_has({ev(tags)}, {literal(v)}), FALSE)"
            return f"(NOT {r})" if negate else r
        a = literal(values(left, right)[0]) if is_literal(left) else ev(left)
        b = literal(values(right, left)[0]) if is_literal(right) else ev(right)
        syms: dict[type[ast.cmpop], str] = {
            ast.Eq: "=",
            ast.NotEq: "<>",
            ast.Lt: "<",
            ast.LtE: "<=",
            ast.Gt: ">",
            ast.GtE: ">=",
        }
        sym = syms[type(op)]
        return f"COALESCE({a} {sym} {b}, {'TRUE' if negate else 'FALSE'})"

    return ev(tree), used


# weights


def _groups(
    attrs: AttrsLike, attr: str | None
) -> tuple[NDArray | None, NDArray | None, list[Any] | None]:
    """(per-row group code, per-row list of codes for tags, names) of `attr`."""
    if attr is None or attr not in attrs:
        raise ValueError(f"unknown attribute {attr!r} (have {sorted(attrs.keys())})")
    kind = attrs.kinds.get(attr)
    v = attrs[attr]
    if kind is AttrKind.TAGS:
        return None, v, attrs.names.get(attr)
    if kind is AttrKind.NUMERIC:
        a = np.asarray(v, float)
        if np.isfinite(a).all() and (a == np.round(a)).all():
            # Integer values group by value.
            uniq, inv = np.unique(a, return_inverse=True)
            return inv.astype(np.int64), None, [int(x) for x in uniq]
        raise ValueError(
            f"{attr!r} is numeric with fractions: group by a category (or bucket it with derive)"
        )
    return np.asarray(v), None, attrs.names.get(attr)


def _code_of(attrs: AttrsLike, attr: str, name: object) -> int:
    names = attrs.names.get(attr) or []
    for i, n in enumerate(names):
        if n == name or str(n) == str(name):
            return i
    raise ValueError(f"{attr!r} has no value {name!r}")


class Term:
    """A rule that turns a dataset's columns into sampling weights, for `Plan(weights=)`.

    Multiply terms to combine them: `forebay.Balance("species") * forebay.Weight("quality")`."""

    @property
    def absolute(self) -> bool:
        """Whether the term fixes uses per epoch (count / repeat), not redistributing them."""
        return False

    def __mul__(self, other: "Term") -> "Product":
        return Product([self, other])

    def factors(self, attrs: AttrsLike, mask: NDArray) -> F64:
        """The term's weight per row.

        Args:
            attrs: The attributes the term refers to.
            mask: The rows that pass `where`.

        Returns:
            A float64 array, one weight per row.
        """
        raise NotImplementedError


@dataclass
class Product(Term):
    """The product of weight terms (what `a * b` builds).

    Args:
        terms: The terms; their weights multiply per row.
    """

    terms: list[Term]

    def __mul__(self, other: Term) -> "Product":
        return Product(self.terms + ([*other.terms] if isinstance(other, Product) else [other]))

    @property
    def absolute(self) -> bool:
        """Whether any term is absolute."""
        return any(t.absolute for t in self.terms)

    def factors(self, attrs: AttrsLike, mask: NDArray) -> F64:
        """The product of the terms' weights per row."""
        out = np.ones(attrs.rows)
        for t in self.terms:
            out *= t.factors(attrs, mask)
        return out


@dataclass
class Balance(Term):
    """Draw rare groups more often, so that batches are more even.

    ```python
    # Every class equally often, whatever its size.
    plan = forebay.Plan(ds, global_batch_size=256, weights=forebay.Balance("label"))

    # Halfway between the stored proportions and equal classes.
    plan = forebay.Plan(
        ds, global_batch_size=256, weights=forebay.Balance("label", alpha=0.5)
    )
    ```

    A group of `n` rows gets a share of the epoch proportional to `n ** alpha`.

    Args:
        attr: The column to balance: a category, tags, or whole numbers.
        alpha: How much of the original imbalance to keep. 0 draws all groups equally often, and 1
            keeps the stored proportions.
        multi: For tags, how a sample with several of them is weighted. `Multi.RAREST` uses its
            rarest tag. `Multi.SUM` adds up the weights of all its tags, as mmdet3d's `CBGSDataset`
            does, and never draws a sample without tags.

    Raises:
        TypeError: `multi` is not a `forebay.Multi`."""

    attr: str
    alpha: float = 0.0
    multi: Multi = Multi.RAREST

    def __post_init__(self) -> None:
        self.multi = Multi.of(self.multi, "Balance(multi=)")

    def factors(self, attrs: AttrsLike, mask: NDArray) -> F64:
        """The `n_g ** (alpha - 1)` weight per row."""
        g, tags, _ = _groups(attrs, self.attr)
        if g is not None:
            n = np.bincount(g[mask & (g >= 0)], minlength=max(int(g.max()) + 1, 1)).astype(float)
            ng = np.where(g >= 0, n[np.clip(g, 0, None)], 1.0)
            return np.asarray(np.power(np.maximum(ng, 1.0), self.alpha - 1.0), dtype=np.float64)
        # _groups gives codes or tags.
        assert tags is not None
        cnt: dict[int, int] = {}
        for x, m in zip(tags, mask):
            if m:
                for t in set(x.tolist()):
                    cnt[t] = cnt.get(t, 0) + 1
        if self.multi is Multi.SUM:
            return np.array(
                [
                    sum(float(max(cnt.get(t, 1), 1)) ** (self.alpha - 1.0) for t in set(x.tolist()))
                    for x in tags
                ],
                float,
            )
        ng = np.array([min((cnt.get(t, 1) for t in x.tolist()), default=1) for x in tags], float)
        return np.power(np.maximum(ng, 1.0), self.alpha - 1.0)


@dataclass
class Mixture(Term):
    """Set how often each group of a category is drawn.

    ```python
    # 30% of the samples come from "code". The other corpora share the rest by size.
    plan = forebay.Plan(
        ds,
        global_batch_size=256,
        weights=forebay.Mixture("corpus", proportion={"code": 0.3}),
    )

    # Use every "rare" row three times per epoch, and the others once.
    plan = forebay.Plan(
        ds,
        global_batch_size=256,
        weights=forebay.Mixture("tier", repeat={"rare": 3}),
    )
    ```

    Give exactly one of `proportion`, `repeat` and `count`. Each group is drawn from in passes of
    its own, each pass in a fresh order, so a small group weighted up repeats while a large one is
    still in its first pass.

    Args:
        attr: The column that names each row's group. It must be a category, not tags.
        proportion: The share of the epoch for each group, from 0 to 1. Groups that you do not name
            divide the remainder by their size. The epoch keeps its length, so more of one group
            means less of the others.
        repeat: How many times each row of a group is used per epoch. Rows of other groups are used
            once. The epoch becomes longer or shorter accordingly.
        count: How many samples to draw from each group per epoch, in total.
        spread: Where each group's samples fall: [`Spread.EVEN`][forebay.Spread] gives every
            batch its share, and `Spread.RANDOM` places them at random within each block of 4,096
            samples. A window plan composes its batches from the pool, and keeps the
            shares over each epoch.

    Raises:
        TypeError: `spread` is not a `forebay.Spread`.
        ValueError: None, or more than one, of `proportion`, `repeat` and `count` is given."""

    attr: str
    proportion: Mapping[str, float] | None = None
    repeat: Mapping[str, float] | None = None
    count: Mapping[str, float] | None = None
    spread: Spread = field(default=Spread.EVEN, kw_only=True)

    def __post_init__(self) -> None:
        if sum(x is not None for x in (self.proportion, self.repeat, self.count)) != 1:
            raise ValueError("Mixture: give exactly one of proportion=, repeat=, count=")
        if not isinstance(self.spread, Spread):
            raise TypeError(f"Mixture(spread=): a forebay.Spread, not {self.spread!r}")

    @property
    def absolute(self) -> bool:
        """Whether the term fixes uses per epoch: true for `repeat` and `count`."""
        return self.proportion is None

    def factors(self, attrs: AttrsLike, mask: NDArray) -> F64:
        """The weight per row of the chosen `proportion`, `repeat` or `count`."""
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
        # The other two returned above.
        assert self.proportion is not None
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
class Schedule(Term):
    """Change a mixture's shares at given steps, with each group going on from where it was.

    ```python
    # 20% code for the first 50,000 steps, then 50%.
    plan = forebay.Plan(
        ds,
        global_batch_size=256,
        weights=forebay.Schedule(
            {
                0: forebay.Mixture("corpus", proportion={"code": 0.2}),
                50_000: forebay.Mixture("corpus", proportion={"code": 0.5}),
            }
        ),
    )
    ```

    From each step on, the mixture of that step sets the shares. Each group's pass goes on across a
    change: no sample of it is skipped or seen twice. A checkpoint loads into a plan whose schedule
    has the same phases up to the checkpoint's step, so phases after it can be added or changed
    during a run.

    Args:
        phases: From each step on, the mixture then, the first at step 0. Every mixture is a
            `Mixture(attr, proportion=)` of the same attribute and spread.

    Raises:
        TypeError: A phase is not a `forebay.Mixture`, or a step not an integer.
        ValueError: No phase at step 0, a negative step, or mixtures of different attributes,
            spreads, or with `repeat` or `count`."""

    phases: Mapping[int, Mixture]

    def __post_init__(self) -> None:
        for step, mix in self.phases.items():
            if not isinstance(mix, Mixture):
                raise TypeError(f"Schedule: a forebay.Mixture at each step, not {mix!r}")
            if isinstance(step, bool) or not isinstance(step, (int, np.integer)):
                raise TypeError(f"Schedule: integer steps, not {step!r}")
        if 0 not in self.phases or any(int(s) < 0 for s in self.phases):
            raise ValueError("Schedule: the first phase starts at step 0, and no step is negative")
        first = self.phases[0]
        for step, mix in self.phases.items():
            if mix.proportion is None:
                raise ValueError(
                    f"Schedule: step {step}'s mixture gives proportion=: repeat= and count= change "
                    "the epoch's length"
                )
            if (mix.attr, mix.spread) != (first.attr, first.spread):
                raise ValueError(
                    "Schedule: every mixture of one attribute and spread "
                    f"(step 0: {first.attr!r}, {first.spread}; step {step}: {mix.attr!r}, "
                    f"{mix.spread})"
                )
        object.__setattr__(
            self, "phases", {int(s): self.phases[s] for s in sorted(self.phases, key=int)}
        )

    @property
    def first(self) -> Mixture:
        """The mixture of step 0."""
        return self.phases[0]

    def factors(self, attrs: AttrsLike, mask: NDArray) -> F64:
        """The weight per row of the first phase's mixture."""
        return self.first.factors(attrs, mask)


@dataclass(frozen=True)
class MixtureParts:
    """A plan's mixture, as the planners take it.

    It holds the attribute, the spread, and each phase's first step and weights, the plan's other
    weight terms included."""

    attr: str
    spread: Spread
    phases: list[tuple[int, Term]]


def mixture_parts(weights: object) -> MixtureParts | None:
    """The mixture of `Plan(weights=)`: a `Mixture` or `Schedule`, alone or in a product.

    Raises:
        ValueError: A product of several mixtures or schedules."""
    if not isinstance(weights, Term):
        return None
    terms: list[Term] = weights.terms if isinstance(weights, Product) else [weights]
    found = [t for t in terms if isinstance(t, (Mixture, Schedule))]
    if not found:
        return None
    if len(found) > 1:
        raise ValueError(
            "Plan(weights=): one Mixture or Schedule: mix over one attribute (combine the columns "
            "into one category)"
        )
    m = found[0]
    rest = [t for t in terms if t is not m]
    steps = list(m.phases.items()) if isinstance(m, Schedule) else [(0, m)]
    first = steps[0][1]
    return MixtureParts(
        first.attr,
        first.spread,
        [(s, Product([*rest, mix]) if rest else mix) for s, mix in steps],
    )


@dataclass
class RepeatFactor(Term):
    """Repeat images that contain rare categories, as is standard for LVIS.

    ```python
    plan = forebay.Plan(
        ds,
        global_batch_size=16,
        weights=forebay.RepeatFactor("categories", thresh=0.001),
    )
    ```

    A category that appears in a fraction `f` of the images has a repeat factor of
    `max(1, sqrt(thresh / f))`. Each image is used as often as its rarest category asks for. No
    image is used less than once, so epochs become longer. This matches detectron2's
    `RepeatFactorTrainingSampler`.

    Args:
        attr: The column with each row's category, or its tags.
        thresh: Categories that appear in a smaller fraction of rows than this are repeated."""

    attr: str
    thresh: float = 0.001
    absolute = True

    def factors(self, attrs: AttrsLike, mask: NDArray) -> F64:
        """The repeat factor `r` per row."""
        g, tags, _ = _groups(attrs, self.attr)
        rows = int(mask.sum()) or 1
        if g is not None:
            f = np.bincount(g[mask & (g >= 0)], minlength=max(int(g.max()) + 1, 1)) / rows
            r = np.maximum(1.0, np.sqrt(self.thresh / np.maximum(f, 1e-12)))
            return np.where(g >= 0, r[np.clip(g, 0, None)], 1.0)
        # _groups gives codes or tags.
        assert tags is not None
        cnt: dict[int, int] = {}
        for x, m in zip(tags, mask):
            if m:
                for t in set(x.tolist()):
                    cnt[t] = cnt.get(t, 0) + 1

        def rf(t: int) -> float:
            return float(max(1.0, (self.thresh / max(cnt.get(t, 0) / rows, 1e-12)) ** 0.5))

        return np.array([max((rf(t) for t in x.tolist()), default=1.0) for x in tags])


@dataclass
class Weight(Term):
    """Use a numeric column as each row's weight.

    ```python
    plan = forebay.Plan(
        ds, global_batch_size=256, weights=forebay.Weight("quality")
    )
    ```

    A row with twice the weight is drawn twice as often. A row with weight 0, or with no value, is
    never drawn.

    Args:
        attr: The column.

    Raises:
        ValueError: The column is not numeric or has negative values. Raised when the plan is first
            used."""

    attr: str

    def factors(self, attrs: AttrsLike, mask: NDArray) -> F64:
        """The attribute's values, NaN as 0."""
        if attrs.kinds.get(self.attr) is not AttrKind.NUMERIC:
            raise ValueError(f"Weight({self.attr!r}) needs a numeric attribute")
        w: F64 = np.nan_to_num(np.asarray(attrs[self.attr], float), nan=0.0)
        if (w < 0).any():
            raise ValueError(f"Weight({self.attr!r}) has negative values")
        return w


def compile_weights(
    attrs: AttrsLike,
    where: str | None,
    weights: Term | None,
    epoch_size: float | None = None,
    keep: NDArray | None = None,
) -> F64:
    """Compile `where`, weights and epoch size to the expected uses per epoch of every row.

    Args:
        attrs: The attributes the spec refers to.
        where: A [`where_mask`][forebay.spec.where_mask] expression, or `None` to keep every row.
        weights: The weight terms, or `None` for uniform.
        epoch_size: Uses per epoch. `None`: fixed by count / repeat terms, else the rows that pass
            `where`.
        keep: A bool mask of the rows to consider (`Plan(rows=)`), combined with `where`; `None`:
            every row.

    Returns:
        A float64 array: expected uses per row (0 = excluded).

    Raises:
        ValueError: `where` excludes every row.
    """
    mask = where_mask(where, attrs) if where else np.ones(attrs.rows, bool)
    if keep is not None:
        mask &= keep
    if not mask.any():
        raise ValueError(
            f"where={where!r}"
            + (" with Plan(rows=)" if keep is not None else "")
            + " excludes every row"
        )
    w = weights.factors(attrs, mask) if weights is not None else np.ones(attrs.rows)
    w = np.where(mask, w, 0.0)
    if epoch_size is not None:
        w *= epoch_size / w.sum()
    elif weights is None or not weights.absolute:
        w *= mask.sum() / w.sum()
    return w


# rules


@dataclass
class Rule:
    """The base class of batch rules, for `Plan(batching=)`.

    Use [`Distinct`][forebay.Distinct], [`Homogeneous`][forebay.Homogeneous] or
    [`PerBatch`][forebay.PerBatch]. A rule composes each batch from a pool of rows, which
    [`StorageWindow`][forebay.StorageWindow] sizes.

    Args:
        attr: The column that the rule looks at. `None` uses the label.
        policy: What to do with a sample that fits no batch. `RulePolicy.CARRY` keeps it for a later
            batch.
        min_share: The fraction of batches that must satisfy the rule. Below it,
            [`Pipeline.check`][forebay.Pipeline.check] reports an error. 0 accepts any plan.

    Raises:
        TypeError: `attr` is not a string, or `policy` is not a `forebay.RulePolicy`.
        ValueError: `min_share` is outside `[0, 1]`."""

    attr: str | None = None
    policy: RulePolicy = field(default=RulePolicy.CARRY, kw_only=True)
    min_share: float = field(default=0.95, kw_only=True)
    #: (the lanes' name of the rule)
    _wire = ""

    def __post_init__(self) -> None:
        self.policy = RulePolicy.of(self.policy, f"{type(self).__name__}(policy=)")
        # Checked at run time: callers may pass anything.
        attr: object = self.attr
        if attr is not None and not isinstance(attr, str):
            raise TypeError(
                f"{type(self).__name__}(attr=): an attribute name or None (the rows' labels)"
            )
        if not 0.0 <= float(self.min_share) <= 1.0:
            raise ValueError(
                f"{type(self).__name__}(min_share={self.min_share}): a share between 0 and 1"
            )

    def spec(self) -> str:
        """The rule's wire name, as the engines take it."""
        return self._wire


@dataclass
class Distinct(Rule):
    """Put at most one row of each group in a batch, such as one clip per video.

    ```python
    plan = forebay.Plan(
        ds,
        global_batch_size=64,
        batching=forebay.Distinct("subject"),
        shuffle=forebay.StorageWindow(),
    )
    ```

    Contrastive training uses this to avoid false negatives.

    Args:
        attr: The column whose values must all differ within a batch. `None` uses the label.
        policy: What to do with a sample that fits no batch. See [`RulePolicy`][forebay.RulePolicy].
        min_share: The fraction of batches that must satisfy the rule, checked by
            `Pipeline.check`."""

    _wire = "distinct"


@dataclass
class Homogeneous(Rule):
    """Fill each batch from a single group, such as images of one orientation.

    ```python
    plan = forebay.Plan(
        ds,
        global_batch_size=16,
        batching=forebay.Homogeneous("orientation"),
        shuffle=forebay.StorageWindow(),
    )
    ```

    Args:
        attr: The column that is the same for all rows of a batch. `None` uses the label.
        policy: What to do with a sample that fits no batch. See [`RulePolicy`][forebay.RulePolicy].
        min_share: The fraction of batches that must satisfy the rule, checked by
            `Pipeline.check`."""

    _wire = "homogeneous"


@dataclass
class PerBatch(Rule):
    """Fill each batch with several rows from each of several groups, as metric learning needs.

    ```python
    # 64 samples: 16 identities with 4 images each.
    plan = forebay.Plan(
        ds,
        global_batch_size=64,
        batching=forebay.PerBatch("identity", k=4),
        shuffle=forebay.StorageWindow(),
    )
    ```

    Args:
        attr: The column that names each row's group. `None` uses the label.
        policy: What to do with a sample that fits no batch. See [`RulePolicy`][forebay.RulePolicy].
        min_share: The fraction of batches that must satisfy the rule, checked by `Pipeline.check`.
        k: The number of rows from each group. It must divide the batch size.

    Raises:
        ValueError: `k` is below 1."""

    k: int = 4

    def __post_init__(self) -> None:
        super().__post_init__()
        if int(self.k) < 1:
            raise ValueError("PerBatch(k): k >= 1")

    def spec(self) -> str:
        """The rule's wire name, `"perbatch:<k>"`."""
        return f"perbatch:{int(self.k)}"


def rule_groups(attrs: AttrsLike, rule: Rule) -> NDArray:
    """Group code per row for a rule.

    Args:
        attrs: The attributes the rule's `attr` refers to.
        rule: The rule.

    Returns:
        A uint32 array. Tags: the row's first tag. Rows with a missing value form their own group.
    """
    g, tags, _ = _groups(attrs, rule.attr)
    if g is None:
        # _groups gives codes or tags.
        assert tags is not None
        g = np.array([int(x[0]) if len(x) else -1 for x in tags], np.int64)
    g = np.asarray(g, np.int64)
    # Missing values form their own group.
    return np.where(g < 0, g.max() + 1 if len(g) else 0, g).astype(np.uint32)


# units: a video sample is an annotated interval, or fixed windows over videos or intervals


@dataclass(frozen=True)
class Intervals:
    """Sample the annotated spans of videos, such as scenes or actions, instead of whole videos.

    ```python
    # One clip from each annotated "walk" action.
    plan = forebay.Plan(
        ds,
        global_batch_size=8,
        units=forebay.Intervals("actions"),
        where="action == 'walk'",
    )
    ```

    The spans come from an annotation set added with `Annotator.from_table(start=, end=)`. Each span
    has the columns of its annotation and those of its video, so filters, weights and rules can use
    both. See [Annotations](../guides/annotations.md).

    Args:
        set: The name of the annotation set."""

    set: str


@dataclass(frozen=True)
class TimeWindows:
    """Cut videos, or annotated spans, into windows of equal length, and sample the windows.

    ```python
    # 5-second windows of each annotated scene.
    plan = forebay.Plan(
        ds, global_batch_size=8, units=forebay.TimeWindows(5.0, within="scenes")
    )
    ```

    Each window has the columns of its video or span. A video or span shorter than `seconds` is one
    window.

    Args:
        seconds: The length of a window, in seconds.
        stride: The time between the starts of two windows, in seconds. `None` places them back to
            back.
        within: The annotation set whose spans to cut. `None` cuts whole videos.
        min_tail: The shortest remainder, in seconds, that gets a window of its own. That window
            ends at the end of the video or span. `None` means half of `seconds`."""

    seconds: float
    stride: float | None = None
    within: str | None = None
    min_tail: float | None = None


@dataclass
class UnitAttributes:
    """The columns of each unit of a plan over videos, as NumPy arrays.

    the pipeline's units of spans returns it. It works like
    [`Attributes`][forebay.annotations.Attributes], with one entry per unit instead of per row.

    Args:
        values: Each column's values, in unit order.
        kinds: Each column's [`AttrKind`][forebay.options.AttrKind].
        names: The values that the codes of each category or tags column stand for.
        row: The dataset row of each unit's video.
        start: The start of each unit, in seconds.
        end: The end of each unit, in seconds.
        intervals: The dataset's interval annotations, by set name.
        stored: The dataset's own number and bool columns, in the types they were written with."""

    values: dict[str, NDArray]
    kinds: dict[str, AttrKind]
    names: dict[str, list[Any]]
    row: NDArray
    start: NDArray
    end: NDArray
    intervals: dict[str, dict[str, Any]] = field(default_factory=dict)
    stored: dict[str, NDArray] = field(default_factory=dict)

    @property
    # The planner's items are units.
    def rows(self) -> int:
        """The number of units."""
        return len(self.row)

    def __getitem__(self, k: str) -> NDArray:
        return self.values[k]

    def __contains__(self, k: object) -> bool:
        return k in self.values

    def keys(self) -> KeysView[str]:
        """The attribute names."""
        return self.values.keys()

    def label(self, attr: str, code: int) -> Any:
        """The name of category code `code` of `attr`: a string, or the integer value."""
        return self.names[attr][code]


def _windows(
    a: NDArray, b: NDArray, seconds: float, stride: float, min_tail: float
) -> tuple[I64, F64, F64]:
    """(span index, start, end) of the windows over spans [a, b) (forebay_plan Segments rule)."""
    idx: list[int] = []
    st: list[float] = []
    en: list[float] = []
    for i, (s, e) in enumerate(zip(a.tolist(), b.tolist())):
        d = e - s
        if d <= seconds:
            idx.append(i)
            st.append(s)
            en.append(e)
            continue
        full = int(np.floor((d - seconds) / stride)) + 1
        for j in range(full):
            idx.append(i)
            st.append(s + j * stride)
            en.append(s + j * stride + seconds)
        covered = (full - 1) * stride + seconds
        if d - covered >= min_tail and d > covered:
            idx.append(i)
            st.append(e - seconds)
            en.append(e)
    return np.asarray(idx, np.int64), np.asarray(st, float), np.asarray(en, float)


def unit_attributes(attrs: AttrsLike, units: Intervals | TimeWindows) -> UnitAttributes:
    """The unit table of `units` over a dataset's attributes.

    Each unit has its row's attributes, its interval's columns (`Intervals` /
    `TimeWindows(within=)`), `seconds` (its length) and `row` (its video, a category).

    Args:
        attrs: The dataset's attributes.
        units: The units: [`Intervals`][forebay.Intervals] or [`TimeWindows`][forebay.TimeWindows].

    Returns:
        The units' attributes and the unit table.

    Raises:
        ValueError: A named interval set is missing, `TimeWindows` needs a `duration_s` attribute
            and there is none, or the units are empty.
        TypeError: `units` is not `Intervals` or `TimeWindows`.
    """

    def interval_set(name: str) -> dict[str, Any]:
        if name not in attrs.intervals:
            raise ValueError(
                f"no interval annotation set {name!r} (have {sorted(attrs.intervals)})"
            )
        return attrs.intervals[name]

    it: dict[str, Any] | None
    if isinstance(units, Intervals):
        it = interval_set(units.set)
        span = np.arange(len(it["row"]))
        row, start, end = (
            np.asarray(it["row"], np.int64),
            np.asarray(it["start"], float),
            np.asarray(it["end"], float),
        )
    elif isinstance(units, TimeWindows):
        if units.seconds <= 0 or (units.stride is not None and units.stride <= 0):
            raise ValueError("Windows: seconds and stride must be > 0")
        if units.within is not None:
            it = interval_set(units.within)
            srow, a, b = (
                np.asarray(it["row"], np.int64),
                np.asarray(it["start"], float),
                np.asarray(it["end"], float),
            )
        else:
            it = None
            if "duration_s" not in attrs:
                raise ValueError(
                    "TimeWindows over whole videos need a duration_s attribute (or use Segments)"
                )
            d = np.asarray(attrs["duration_s"], float)
            if np.isnan(d).any():
                raise ValueError(
                    "Windows: some videos have no duration_s (use Segments, which probes them)"
                )
            srow, a, b = np.arange(len(d)), np.zeros(len(d)), d
        stride = units.stride or units.seconds
        tail = units.seconds / 2 if units.min_tail is None else units.min_tail
        span, start, end = _windows(a, b, float(units.seconds), float(stride), float(tail))
        row = srow[span]
    else:
        raise TypeError(f"units: Intervals or Windows, not {type(units).__name__}")
    keep = end > start
    if not keep.all():
        span, row, start, end = span[keep], row[keep], start[keep], end[keep]
    if not len(row):
        raise ValueError(f"{units} gives no units")
    vals = {k: attrs[k][row] for k in attrs.keys()}
    kinds, names = dict(attrs.kinds), dict(attrs.names)
    if it is not None:
        for c, k in it["kinds"].items():
            if c in vals:
                raise ValueError(f"interval column {c!r} is also a row attribute; rename one")
            vals[c], kinds[c] = np.asarray(it[c])[span], k
            if c in it["names"]:
                names[c] = it["names"][c]
    if "seconds" not in vals:
        vals["seconds"], kinds["seconds"] = end - start, AttrKind.NUMERIC
    # The unit's video, e.g. Distinct("row"): one unit per video in a batch.
    if "row" not in vals:
        vals["row"], kinds["row"] = row.astype(np.int32), AttrKind.CATEGORY
    return UnitAttributes(
        vals, kinds, names, row, start, end, stored={k: v[row] for k, v in attrs.stored.items()}
    )
