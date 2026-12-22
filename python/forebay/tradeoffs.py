"""`Pipeline.tradeoffs()`: the cost / quality curve of a pipeline's sampling and read plans.

Each candidate plan (shuffle, window reuse / pool / block) is planned with plan_view (no IO) and
estimated with PlanView.estimate (the pipelined throughput model), giving per candidate:
- samples_per_s and the binding stage (io / decode / h2d / train) under the estimate's assumptions,
- gets_per_sample, mb_per_sample (fetched) and usd_per_epoch for GETs (object storage pricing),
- read_per_use: fetched bytes / bytes the samples use (< 1: reuse; > 1: over-read; over a short
  horizon window plans also count the window prefetched for the next steps),
- diversity: distinct labels per batch vs i.i.d. sampling (1 = as random as i.i.d.), when the
  samples have labels,
- well_formed: the share of batches that meet the plan's rule, when it has one.
- pool_hits: the share of decode work the decoded pool serves (audio: clips; patches: chunks),
  when a candidate's (or the pipeline's) Tuning sets decoded_pool_mb.
A candidate may carry `tuning` (a Tuning) besides Plan overrides, e.g. to compare pool sizes:
{"window": StorageWindow(reuse=4),
"tuning": Tuning(pools=forebay.tuning.Pools(decoded_pool_mb=2048))}.
Candidates no other candidate beats on samples/s, GETs and diversity at once are marked `pareto`.
Every number is a pure function of the spec (deterministic), so the curve can be computed before
training and re-checked any time.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NotRequired, TypeAlias, TypedDict, Unpack

import numpy as np

from forebay.plan_view import EstimateKw

if TYPE_CHECKING:
    from forebay import Pipeline

USD_PER_1000_GET = 0.0004
"""S3 standard GET price per 1000 requests."""


Candidate: TypeAlias = dict[str, Any]
"""A candidate: `Plan` field overrides (shuffle, window, rule, ...).

It optionally carries `tuning` (a `Tuning` for the pipeline)."""


class TradeoffRow(TypedDict):
    """The estimated numbers for one candidate plan: a row of `Tradeoffs`.

    Attributes:
        plan: The candidate's label: its overrides, as text.
        overrides: The candidate's `Plan` overrides, and its `tuning` if it has one.
        samples_per_s: The estimated throughput.
        binding: The stage that limits the estimate under its assumptions: IO, decode,
            host-to-device copy or training.
        gets_per_sample: GET requests per sample.
        mb_per_sample: MB fetched per sample.
        read_per_use: The bytes fetched divided by the bytes the samples use. Below 1 means reads
            are reused; above 1 means bytes are read and not used.
        usd_per_epoch: The cost of one epoch's GET requests, at object-storage prices.
        diversity: Distinct labels per batch relative to independent sampling from the plan's label
            distribution, where 1 is as random as independent draws: the median over windows spread
            through the first epochs and the ranks
            (`forebay.tools.plan_metrics.diversity_across`). `None` when there are no labels.
        diversity_min: The lowest window's diversity: where the plan mixes worst.
        spread: How much the counts of each label vary between batches in the worst window, as a
            multiple of a true shuffle's: 1 is a true shuffle. `None` when there are no labels.
        missing: The most labels the plan uses that one window held none of.
        well_formed: The share of batches that meet the plan's rule. `None` when there is no rule.
        distinct_units: The number of distinct units in the planned steps.
        pool_hits: The decoded pool's share of the decode work. `None` when there is no pool.
        pareto: Whether no other candidate beats this one on samples/s, GET requests and diversity
            at once. It is set once every row exists.
    """

    plan: str
    overrides: Candidate
    samples_per_s: float
    binding: str
    gets_per_sample: float
    mb_per_sample: float
    read_per_use: float
    usd_per_epoch: float
    diversity: float | None
    diversity_min: float | None
    spread: float | None
    missing: int | None
    well_formed: float | None
    distinct_units: int | None
    pool_hits: float | None
    pareto: NotRequired[bool]


def default_candidates(pipe: Pipeline) -> list[Candidate]:
    """Return the plan overrides worth comparing for `pipe`: classic plans and a small window grid.

    Args:
        pipe: The pipeline to compare plans for. Pipelines with a rule get window plans only.
    """
    from forebay import Runs, Shuffle, StorageWindow

    cands: list[Candidate] = []
    # A rule needs a window plan: no classic candidates then.
    if pipe.plan.rule is None:
        cands.append({"shuffle": Shuffle.GLOBAL, "window": None})
        if pipe._video is None and pipe._patches is None:
            cands.append({"shuffle": Runs(min(64, pipe.plan.local_batch_size)), "window": None})
    for block in (2, 8, 32):
        for reuse in (1, 4):
            cands.append({"window": StorageWindow(reuse=reuse, pool_mb=256, block_mb=block)})
    return cands


def _label(c: Candidate) -> str:
    w = c.get("window")
    parts = [f"shuffle={c['shuffle']}"] if "shuffle" in c else []
    if w is not None:
        parts.append(f"window(reuse={w.reuse}, pool={w.pool_mb}MB, block={w.block_mb}MB)")
    elif "window" in c:
        parts.append("no window")
    t = c.get("tuning")
    if t is not None and t.pools.decoded_pool_mb:
        parts.append(f"pool={t.pools.decoded_pool_mb}MB")
    parts += [f"{k}={v}" for k, v in c.items() if k not in ("shuffle", "window", "tuning")]
    return ", ".join(parts)


def _pareto(rows: list[TradeoffRow]) -> None:
    """Mark rows not dominated on samples_per_s, gets_per_sample, diversity and spread."""

    def key(r: TradeoffRow) -> tuple[float, float, float, float]:
        div = r.get("diversity")
        # A plan is as good as its worst window.
        div = r.get("diversity_min", div)
        # Below 1.2 a spread is as good as a true shuffle's.
        spread = max(r["spread"] or 0.0, 1.2)
        return (r["samples_per_s"], -r["gets_per_sample"], div if div is not None else 0.0, -spread)

    ks = [key(r) for r in rows]
    for i, r in enumerate(rows):
        r["pareto"] = not any(
            all(b >= a for a, b in zip(ks[i], ks[j])) and ks[j] != ks[i]
            for j in range(len(rows))
            if j != i
        )


class Tradeoffs(list[TradeoffRow]):
    """One `TradeoffRow` per candidate plan, in the order given.

    Candidates no other candidate beats on samples/s, GETs and diversity at once have `pareto` set.
    """

    def text(self) -> str:
        """Return the table of candidates, Pareto rows marked with `*`."""
        head = (
            f"{'plan':<58} {'samples/s':>10} {'bound':>7} {'GET/smp':>8} {'MB/smp':>7} "
            f"{'read/use':>8} "
            f"{'$/epoch':>8} {'divers.':>7} {'div.min':>7} {'spread':>6} {'missing':>7} "
            f"{'rule ok':>7} "
            f"{'pool':>6}"
        )
        lines = [head]
        for r in self:
            # v: a float, or None when not applicable.
            def f(v: object, fmt: str) -> str:
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    return "-".rjust(
                        int("".join(ch for ch in fmt.split(".")[0] if ch.isdigit()) or 0)
                    )
                return format(v, fmt)

            lines.append(
                f"{('* ' if r['pareto'] else '  ') + r['plan']:<58} "
                f"{f(r['samples_per_s'], '10.0f')} "
                f"{r['binding']:>7} {f(r['gets_per_sample'], '8.3f')} "
                f"{f(r['mb_per_sample'], '7.3f')} "
                f"{f(r['read_per_use'], '8.2f')} {f(r['usd_per_epoch'], '8.4f')} "
                f"{f(r['diversity'], '7.2f')} "
                f"{f(r.get('diversity_min'), '7.2f')} {f(r['spread'], '6.1f')} "
                f"{f(r.get('missing'), '7d')} "
                f"{f(r['well_formed'], '7.1%')} {f(r.get('pool_hits'), '6.0%')}"
            )
        lines.append(
            "* = Pareto (no other plan is faster, uses fewer GETs and mixes as well at once)"
        )
        return "\n".join(lines)


def tradeoffs(
    pipe: Pipeline,
    candidates: list[Candidate] | None = None,
    steps: int = 300,
    print_report: bool = True,
    **estimate_kw: Unpack[EstimateKw],
) -> Tradeoffs:
    """Compare the cost and quality of candidate sampling and read plans, before training.

    Each candidate is planned with `plan_view`, which reads no data, and estimated with
    `PlanView.estimate`, the pipelined throughput model. `TradeoffRow` lists the numbers reported
    for each candidate. Every number depends only on the spec, so the comparison can be made before
    training and repeated at any time with the same result.
    `Pipeline.tradeoffs()` calls this function.

    Besides `Plan` overrides, a candidate may carry `tuning`, for example to compare pool sizes:

    ```python
    {
        "window": forebay.StorageWindow(reuse=4),
        "tuning": forebay.Tuning(pools=forebay.tuning.Pools(decoded_pool_mb=2048)),
    }
    ```

    Args:
        pipe: The pipeline to compare plans for.
        candidates: Dictionaries of `Plan` overrides, optionally with `tuning`. `None` uses
            `default_candidates(pipe)`.
        steps: The steps planned for each candidate.
        print_report: Print the table.
        **estimate_kw: Arguments for `PlanView.estimate`, such as `latency_ms`, `bandwidth_gbps`,
            `concurrency`, `decode_ms_per_sample`, `decode_threads` and `step_ms`. Without a decode
            cost, the comparison covers IO only.

    Returns:
        A `Tradeoffs` with one row per candidate.
    """
    from forebay.check import _rule_share, _units_and_groups
    from forebay.tools.plan_metrics import diversity_across

    rows = Tradeoffs()
    for c in candidates or default_candidates(pipe):
        over = {k: v for k, v in c.items() if k != "tuning"}
        plan = replace(pipe.plan, **over)
        p = replace(pipe, plan=plan, _tuning=c.get("tuning", pipe._tuning))
        view = p._view(steps=steps, resolve=p._video is not None)
        est = view.estimate(**estimate_kw)
        s = view.summary()
        sm, st = view.samples, view.steps
        n = max(len(sm["step"]), 1)
        fetched, used = (
            float(st["fetched"].sum()) if "fetched" in st else math.nan,
            float(st["bytes"].sum()) if "bytes" in st else math.nan,
        )
        gets = float(st["gets"].sum()) if "gets" in st else math.nan
        epoch_uses = view.epoch_samples
        div = div_min = spread = missing = None
        dist = p._distribution()
        if dist is not None and np.count_nonzero(dist[1] > 0) > 1:
            across = diversity_across(p, steps=min(steps, 50))
            div, div_min, spread, missing = (
                across["diversity_median"],
                across["diversity_min"],
                across["spread_max"],
                across["missing_max"],
            )
        _, rule, groups = _units_and_groups(p)
        wf = _rule_share(rule, groups, sm, "unit" if "unit" in sm else "row")
        pool = None
        if "pool_hits" in st and st["pool_hits"].sum() > 0:
            pool = float(
                st["pool_hits"].sum()
                / max(st["chunks"].sum() if "chunks" in st else st["samples"].sum(), 1)
            )
        rows.append(
            {
                "pool_hits": pool,
                "plan": _label(c),
                "overrides": c,
                "samples_per_s": float(est["samples_per_s"]),
                "binding": est["binding"],
                "gets_per_sample": gets / n,
                "mb_per_sample": fetched / n / 1e6,
                "read_per_use": fetched / used if used else math.nan,
                "usd_per_epoch": gets / n * epoch_uses / 1000 * USD_PER_1000_GET,
                "diversity": div,
                "diversity_min": div_min,
                "spread": spread,
                "missing": missing,
                "well_formed": wf,
                "distinct_units": s.get("distinct_units"),
            }
        )
    _pareto(rows)
    if print_report:
        print(rows.text())
    return rows
