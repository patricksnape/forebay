"""How good a plan's order is: each property against a true shuffle's, without reading data.

[`Plan.quality`][forebay.Plan.quality] plans whole epochs on every rank and measures what they hold.
A true shuffle is a fresh, uniformly random order each epoch, as `torch.randperm` gives."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np

from forebay._typing import F64, I64, NDArray
from forebay.options import Last, Shuffle, Verdict, ViewKind

if TYPE_CHECKING:
    from forebay import Pipeline

#: A plan's class counts or storage neighbours are poor above this multiple of a true shuffle's.
POOR_RATIO = 1.5
#: and only when chance would not explain the excess: this many standard deviations.
POOR_SIGMA = 6.0
#: A correlation below this is not reported, and one above `SAME_ORDER` is always poor.
SMALL_CORRELATION = 0.1
SAME_ORDER = 0.9


@dataclass(frozen=True)
class Measure:
    """One property of a plan, measured and compared with a true shuffle's.

    Args:
        name: The property.
        verdict: Whether it is as good as a true shuffle's.
        measured: The value the plan has.
        expected: The value a true shuffle has, or `None` when the property is yes or no.
        detail: The result in words.
        fix: What to change (empty: nothing to suggest).
    """

    name: str
    verdict: Verdict
    measured: float
    expected: float | None
    detail: str
    fix: str = ""


class PlanQuality(list[Measure]):
    """The properties [`Plan.quality`][forebay.Plan.quality] measured, in reading order.

    `print(quality)` shows one line per property."""

    def __init__(self, measures: list[Measure], title: str) -> None:
        super().__init__(measures)
        self.title = title

    @property
    def ok(self) -> bool:
        """Whether no property is poor."""
        return not self.poor

    @property
    def poor(self) -> list[Measure]:
        """The properties that are worse than a true shuffle's."""
        return [m for m in self if m.verdict is Verdict.POOR]

    def __getitem__(self, key: Any) -> Any:
        """The measure at an index, or the one with a name."""
        if isinstance(key, str):
            for m in self:
                if m.name == key:
                    return m
            raise KeyError(f"no measure {key!r} (have {[m.name for m in self]})")
        return super().__getitem__(key)

    def __str__(self) -> str:
        """Return the title and one line per property, with a poor one's fix indented below."""
        out = [self.title]
        for m in self:
            out.append(f"  {m.verdict.value:<5} {m.name:<11} {m.detail}")
            if m.fix:
                out.append(f"{'':<20}fix: {m.fix}")
        return "\n".join(out)

    def __repr__(self) -> str:
        return str(self)


class Window(TypedDict):
    """One window of `diversity_across`."""

    epoch: int
    rank: int
    start: int
    diversity: float
    spread: float | None
    missing: int | None


class Across(TypedDict):
    """`diversity_across`: diversity over windows spread through a plan's epochs and ranks."""

    by: str
    baseline: str
    windows: list[Window]
    diversity_min: float
    diversity_median: float
    #: The largest and the median spread of a window (None: one group).
    spread_max: float | None
    spread_median: float | None
    #: The most intended groups any one window held none of (None with the "window" baseline).
    missing_max: int | None
    #: Steps between consecutive uses of one row within a window (None when no row repeats).
    repeat_steps_min: int | None
    repeat_steps_median: float | None


class StorageModel(TypedDict, total=False):
    """The storage model for `compare(storage=)`.

    `PlanView.estimate`'s latency, bandwidth and concurrency. A missing or `None` field takes the
    source's default."""

    latency_ms: float | None
    bandwidth_gbps: float | None
    concurrency: int | None


@dataclass
class _Order:
    """The samples of whole epochs over all ranks, sorted by position."""

    step: I64
    position: I64
    epoch: I64
    #: What the plan samples: the unit, or the row where a row is the unit.
    key: I64
    row: I64
    rank: I64


def spread(codes: I64, step: I64, intended: NDArray) -> tuple[float, float]:
    """How unevenly batches hold their groups, against independent draws.

    The chi-square statistic of each batch's group counts, averaged and divided by its expectation
    under independent draws. 1 is a true shuffle, however large the batch or long the tail of rare
    groups; below 1 the batches are more even than chance.

    Args:
        codes: Each sample's group. Negative codes are left out.
        step: Each sample's step.
        intended: Each group's expected uses.

    Returns:
        The ratio and its standard error under independent draws. `nan` with fewer than two groups.
    """
    p = np.asarray(intended, np.float64)
    p = p / max(p.sum(), 1e-300)
    held = np.flatnonzero(p > 0)
    keep = codes >= 0
    codes, step = codes[keep], step[keep]
    if len(held) < 2 or not len(codes):
        return math.nan, math.nan
    size = np.bincount(step - step.min()).astype(np.float64)
    at = (np.cumsum(size > 0) - 1)[step - step.min()]
    size = size[size > 0]
    pairs = np.sort(at * len(p) + codes)
    first = np.flatnonzero(np.diff(pairs, prepend=-1))
    pair, count = pairs[first], np.diff(first, append=len(pairs))
    b, g = pair // len(p), pair % len(p)
    known = p[g] > 0
    # sum_k (c - n p)^2 / (n p) = sum_k c^2 / (n p) - n
    chi = np.bincount(
        b[known], weights=count[known] ** 2.0 / (size[b[known]] * p[g[known]]), minlength=len(size)
    )
    chi -= size
    k, batch = len(held), float(np.mean(size))
    var = 2 * (k - 1) + max(float((1 / p[held]).sum()) - k * k - 2 * k + 2, 0) / batch
    return float(chi.mean() / (k - 1)), math.sqrt(var / len(size)) / (k - 1)


def _order(pipe: Pipeline, epochs: int) -> _Order:
    world = pipe.plan.world_size
    cols: dict[str, list[I64]] = {
        f: [] for f in ("step", "position", "epoch", "key", "row", "rank")
    }
    start, end = pipe._epoch_bounds(0)[0], pipe._epoch_bounds(epochs - 1)[1]
    for rank in range(world):
        p = pipe if world == 1 else replace(pipe, plan=replace(pipe.plan, rank=rank))
        s = p._view(steps=end - start, start=start).samples
        row = np.asarray(s["row"], np.int64)
        if "window" in s and "source" in s:
            # A token window is its source's stream position.
            key = np.asarray(s["source"], np.int64) << 40 | np.asarray(s["window"], np.int64)
        else:
            key = np.asarray(s.get("unit", row), np.int64)
        for name, v in (
            ("step", s["step"]),
            ("position", s["position"]),
            ("epoch", s["epoch"]),
            ("key", key),
            ("row", row),
            ("rank", np.full(len(row), rank)),
        ):
            cols[name].append(np.asarray(v, np.int64))
    c = {k: np.concatenate(v) for k, v in cols.items()}
    keep = c["epoch"] < epochs
    order = np.flatnonzero(keep)[np.argsort(c["position"][keep], kind="stable")]
    return _Order(**{k: v[order] for k, v in c.items()})


def _correlation(a: NDArray, b: NDArray) -> float:
    if len(a) < 3 or a.min() == a.max() or b.min() == b.max():
        return 0.0
    return float(np.corrcoef(a.astype(np.float64), b.astype(np.float64))[0, 1])


def _coverage(pipe: Pipeline, o: _Order, weights: F64 | None, epochs: int) -> Measure:
    """Whether each epoch uses every sample as often as the plan says."""
    n = int(o.key.max()) + 1
    if weights is not None:
        n = max(n, len(weights))
    elif pipe._units is None:
        n = max(n, pipe._attributes().rows)
    worst, uses_min, uses_max, left, again = 0.0, math.inf, 0, 0, 0
    for e in range(epochs):
        uses = np.bincount(o.key[o.epoch == e], minlength=n)
        if weights is not None and len(weights) == n:
            want, kept = weights, weights > 0
            short = np.maximum(np.floor(want + 1e-9) - uses, 0)
        else:
            each = max(int(np.bincount(uses).argmax()), 1)
            want, kept = np.full(n, float(each)), np.ones(n, bool)
            short = np.maximum(want - uses, 0.0)
        extra = np.maximum(uses - np.ceil(want - 1e-9), 0)
        worst = max(worst, float(short.sum() + extra.sum()) / max(float(want.sum()), 1.0))
        left, again = max(left, int(short.sum())), max(again, int(extra.sum()))
        uses_min = min(uses_min, int(uses[kept].min()))
        uses_max = max(uses_max, int(uses[kept].max()))
    name = "coverage"
    if worst == 0:
        if uses_min == uses_max:
            times = {1: "once", 2: "twice"}.get(uses_max, f"{uses_max} times")
            return Measure(
                name, Verdict.OK, 1.0, 1.0, f"every sample is used exactly {times} in each epoch"
            )
        return Measure(
            name,
            Verdict.OK,
            1.0,
            1.0,
            f"every sample is used as often as its weight says: {uses_min} to {uses_max} times an "
            "epoch",
        )
    parts = [f"{left:,} uses left out"] if left else []
    parts += [f"{again:,} more than planned"] if again else []
    detail = f"samples are used {uses_min} to {uses_max} times an epoch: {' and '.join(parts)}"
    verdict = Verdict.POOR
    if pipe.plan._last is Last.DROP and not again:
        verdict, detail = Verdict.NOTE, f"{detail} (Last.DROP leaves out an epoch's end)"
    elif not left and again < pipe.plan.global_batch_size:
        verdict, detail = Verdict.NOTE, f"{detail}, to fill the last batch"
    elif worst < 0.01:
        verdict = Verdict.NOTE
    return Measure(name, verdict, 1 - worst, 1.0, detail)


def _ranks(pipe: Pipeline, o: _Order) -> Measure:
    """Whether the ranks share no sample and together hold the whole batch."""
    world = pipe.plan.world_size
    # Positions are sorted.
    repeated = int(np.count_nonzero(np.diff(o.position) == 0))
    whole = np.array_equal(o.position, np.arange(o.position[0], o.position[0] + len(o.position)))
    if not repeated:
        detail = f"the {world} ranks never deliver the same sample"
        detail += " and leave none out" if whole else ""
        return Measure("ranks", Verdict.OK, 0.0, 0.0, detail)
    shared = repeated / len(o.position)
    return Measure(
        "ranks", Verdict.POOR, shared, 0.0, f"{shared:.1%} of samples reach several ranks"
    )


def _independent(row: I64) -> float:
    """How many independent draws the order amounts to: rows that move together count as one.

    The number of samples over the autocorrelation time of the rows along the order."""
    n = len(row)
    x = row.astype(np.float64) - row.mean()
    power = np.abs(np.fft.rfft(x, 2 * n)) ** 2
    acf = np.fft.irfft(power)[:n] / (np.arange(n, 0, -1))
    if acf[0] <= 0:
        return 1.0
    acf = acf / acf[0]
    end = int(np.argmax(acf < 0.05)) if (acf < 0.05).any() else n
    return max(n / (1 + 2 * float(acf[1:end].sum())), 1.0)


def _judge(r: float, independent: float) -> Verdict:
    """The verdict on a correlation of an order, 0 in expectation for a shuffle."""
    if abs(r) > SAME_ORDER:
        return Verdict.POOR
    if abs(r) <= SMALL_CORRELATION:
        return Verdict.OK
    return Verdict.POOR if abs(r) > 5 / math.sqrt(independent) else Verdict.NOTE


def _chance(independent: float) -> str:
    return (
        f"; rows move in groups, about {independent:,.0f} an epoch, so chance gives up to "
        f"{min(3 / math.sqrt(independent), 1):.2f}"
    )


def _epochs(o: _Order) -> Measure | None:
    """How much one epoch's order tells about the next's, from the samples each uses once."""
    first, second = o.key[o.epoch == 0], o.key[o.epoch == 1]
    if np.array_equal(first, second):
        return Measure("epochs", Verdict.POOR, 1.0, 0.0, "every epoch has the same order", _FIX)
    n = int(max(first.max(initial=0), second.max(initial=0))) + 1
    once = (np.bincount(first, minlength=n) == 1) & (np.bincount(second, minlength=n) == 1)
    if np.count_nonzero(once) < 100:
        return None
    place = np.zeros((2, n), np.int64)
    place[0, first], place[1, second] = np.arange(len(first)), np.arange(len(second))
    r = _correlation(place[0, once], place[1, once])
    independent = min(_independent(o.row[o.epoch == e]) for e in (0, 1))
    verdict = _judge(r, independent)
    if verdict is Verdict.OK:
        detail = f"one epoch's order does not predict the next's (correlation {r:+.3f})"
        return Measure("epochs", verdict, r, 0.0, detail)
    if verdict is Verdict.NOTE:
        detail = f"unclear whether one epoch's order resembles the next's (correlation {r:+.3f}"
        return Measure("epochs", verdict, r, 0.0, detail + _chance(independent) + ")")
    detail = f"one epoch's order resembles the next's (correlation {r:+.3f}, 0 when shuffled"
    return Measure("epochs", verdict, r, 0.0, detail + ")", _FIX)


_FIX = "Plan(shuffle=forebay.Shuffle.GLOBAL) for training; keep the storage order for evaluation"


def _storage(o: _Order, epochs: int) -> Measure:
    """How far the order follows the storage order."""
    rows = [o.row[o.epoch == e] for e in range(epochs)]
    rs = [_correlation(np.arange(len(x)), x) for x in rows]
    worst = max(range(epochs), key=lambda e: abs(rs[e]))
    r, independent = rs[worst], _independent(rows[worst])
    verdict = _judge(r, independent)
    if verdict is Verdict.OK:
        detail = f"the order does not follow the storage order (correlation {r:+.3f})"
        return Measure("order", verdict, r, 0.0, detail)
    if verdict is Verdict.NOTE:
        detail = f"unclear whether the order follows the storage order (correlation {r:+.3f}"
        return Measure("order", verdict, r, 0.0, detail + _chance(independent) + ")")
    detail = f"the order follows the storage order (correlation {r:+.3f}, 0 when shuffled"
    return Measure("order", verdict, r, 0.0, detail + ")", _FIX)


def _neighbours(o: _Order, weights: F64 | None) -> tuple[float, float]:
    """Pairs of storage neighbours that share a batch: (against a true shuffle, standard error)."""
    if weights is not None and len(weights) > int(o.row.max()):
        kept = np.flatnonzero(weights > 0)
        p = weights[kept] / weights[kept].sum()
    else:
        kept = np.arange(int(o.row.max()) + 1)
        p = np.full(len(kept), 1 / len(kept))
    place = np.zeros(int(kept[-1]) + 1, np.int64)
    place[kept] = np.arange(len(kept))
    n = len(kept) + 1
    pairs = np.sort(o.step * n + place[o.row])
    together = float(np.count_nonzero(np.diff(pairs) == 1))
    sizes = np.bincount(o.step - o.step.min()).astype(np.float64)
    expected = float((sizes * (sizes - 1)).sum() * (p[1:] * p[:-1]).sum())
    if expected <= 0:
        return math.nan, math.nan
    return together / expected, 1 / math.sqrt(expected)


def _mixing(pipe: Pipeline, row: I64, step: I64, by: str | None) -> Measure | None:
    """How evenly batches hold the values of `by`. `None` without a column that groups rows."""
    dist = pipe._distribution(by)
    if dist is None:
        return None
    plan = pipe.plan
    codes, intended = dist
    name = by or (plan._rule.attr if plan._rule is not None and plan._rule.attr else "label")
    ratio, err = spread(codes[row], step, intended)
    groups = int(np.count_nonzero(np.asarray(intended) > 0))
    if math.isnan(ratio):
        return None
    sd = math.sqrt(max(ratio, 0))
    if plan._rule is not None:
        detail = (
            f"the batch rule sets how {groups:,} {name} values mix: counts per batch vary "
            f"{sd:.2f}x a true shuffle's"
        )
        return Measure("mixing", Verdict.NOTE, sd, 1.0, detail)
    elif ratio > POOR_RATIO and (ratio - 1) > POOR_SIGMA * err:
        return Measure(
            "mixing",
            Verdict.POOR,
            sd,
            1.0,
            f"counts per batch of the {groups:,} {name} values vary {sd:.1f}x a true shuffle's",
            "forebay.StorageWindow with a larger pool_mb or a smaller block_mb, or prime "
            "the dataset (a primed copy is stored in random order)"
            if plan._window is not None
            else "forebay.Shuffle.GLOBAL, wider forebay.Blocks(b, w), or prime the dataset "
            "(a primed copy is stored in random order)",
        )
    else:
        detail = (
            f"batches mix the {groups:,} {name} values as a true shuffle does (counts vary "
            f"{sd:.2f}x)"
        )
        return Measure("mixing", Verdict.OK, sd, 1.0, detail)


def mixing(pipe: Pipeline, steps: int = 200) -> Measure | None:
    """The `mixing` measure over `steps` steps in four stretches of the first epoch.

    Args:
        pipe: The pipeline whose plan to measure.
        steps: The steps to plan, over the stretches together.

    Returns:
        The measure, or `None` when the plan samples parts of rows or no label groups them.
    """
    if pipe._units is not None or pipe._distribution() is None:
        return None
    start, end = pipe._epoch_bounds(0)
    each = max(min(steps, end - start) // 4, 1)
    starts = sorted({start + (end - start - each) * i // 3 for i in range(4)})
    views = [pipe._view(steps=each, start=s).samples for s in starts]
    row, step = (
        np.concatenate([np.asarray(v[k], np.int64) for v in views]) for k in ("row", "step")
    )
    return _mixing(pipe, row, step, None) if len(row) else None


def quality(pipe: Pipeline, epochs: int = 2, by: str | None = None) -> PlanQuality:
    """Measure `pipe`'s plan ([`Plan.quality`][forebay.Plan.quality])."""
    if epochs < 1:
        raise ValueError(f"quality(epochs={epochs}): at least 1")
    plan = pipe.plan
    o = _order(pipe, epochs)
    title = (
        f"plan quality: {epochs} epoch{'s' if epochs > 1 else ''} of "
        f"{np.count_nonzero(o.epoch == 0):,} samples in batches of {plan.global_batch_size:,}, "
        f"shuffle={plan.shuffle!r}"
    )
    if not len(o.key):
        return PlanQuality([], title)
    kind = pipe._view(steps=1).kind
    tokens = kind is ViewKind.TOKENS
    w = None if tokens else pipe._spec()[0]
    weights = None if w is None else np.asarray(w, np.float64)
    out: list[Measure] = []
    if not tokens:
        out.append(_coverage(pipe, o, weights, epochs))
    if plan.world_size > 1:
        out.append(_ranks(pipe, o))
    again = _epochs(o) if epochs > 1 and not tokens else None
    if again is not None:
        out.append(again)
    out.append(_storage(o, epochs))
    if by is not None and pipe._units is not None:
        raise ValueError(
            f"quality(by={by!r}): grouping needs a plan of rows; this plan samples parts of rows"
        )
    mixed = None if tokens else _mixing(pipe, o.row, o.step, by)
    if mixed is not None:
        out.append(mixed)
    if not tokens and pipe._units is None:
        near, err = _neighbours(o, weights)
        if not math.isnan(near):
            clumped = near > POOR_RATIO and near - 1 > POOR_SIGMA * err
            detail = f"storage neighbours share a batch {near:.2f}x as often as in a true shuffle"
            verdict = Verdict.OK
            fix = ""
            if clumped:
                verdict = Verdict.NOTE
                detail = (
                    f"storage neighbours share a batch {near:,.0f}x as often as in a true shuffle: "
                    "fine if neighbouring rows are unrelated"
                )
                if mixed is None:
                    fix = "name a column that should mix, such as quality(by='source')"
            out.append(Measure("neighbors", verdict, near, 1.0, detail, fix))
    if plan.shuffle is Shuffle.NONE and plan._window is None:
        title += " (storage order: for evaluation)"
    return PlanQuality(out, title)


def compare(
    pipe: Pipeline,
    strategies: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    epochs: int = 3,
    html_path: str = "plan_report.html",
    storage: StorageModel | None = None,
    decode_ms_per_sample: float | None = None,
    decode_threads: int = 1,
    heatmaps: Sequence[str] | None = None,
    title: str | None = None,
    theme_toggle: bool = True,
) -> dict[str, dict[str, Any]]:
    """Write an HTML report on a pipeline's plan, and other ways to read its data.

    It starts with the plan's quality ([`Plan.quality`][forebay.Plan.quality]), then compares the
    plan with the other strategies over `epochs` epochs.

    Args:
        pipe: The pipeline. Its own plan is the strategy named "your plan".
        strategies: Each other strategy's name mapped to its `Plan` overrides, such as
            `{"shuffle": forebay.Runs(64)}` or
            `{"shuffle": forebay.StorageWindow(reuse=4), "batching": forebay.Distinct()}`. `None`
            compares a global shuffle, `Runs`, `Blocks` and storage windows of several sizes,
            without those that cannot hold the plan's batch rule.
        epochs: The epochs to plan.
        html_path: The path of the HTML report.
        storage: The storage model for `PlanView.estimate`. `None` uses the defaults for the source.
        decode_ms_per_sample: The decode time per sample, for the estimate. `None` leaves decoding
            unmodelled.
        decode_threads: The decode threads that share the per-sample cost.
        heatmaps: The strategies to draw a heatmap of labels against steps for. `None` draws the
            first strategy, the least diverse one and up to four window strategies.
        title: The report's title.
        theme_toggle: Include a light and dark theme switch.

    Returns:
        The metrics of each strategy, by name."""
    from forebay._plan_report import write_report

    return write_report(
        pipe,
        strategies,
        epochs=epochs,
        html_path=html_path,
        storage=storage,
        decode_ms_per_sample=decode_ms_per_sample,
        decode_threads=decode_threads,
        heatmaps=heatmaps,
        title=title,
        theme_toggle=theme_toggle,
    )
