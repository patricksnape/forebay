"""Sampling-quality and efficiency metrics of a PlanView (pure numpy; no data read)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, TypedDict

import numpy as np

from forebay._typing import NDArray
from forebay.quality import spread

if TYPE_CHECKING:
    from forebay import Pipeline
    from forebay.plan_view import PlanView


def expected_distinct(freq: NDArray, batch: int) -> float:
    """Expected distinct labels in a batch of `batch` i.i.d. draws from label frequencies `freq`."""
    p = freq / freq.sum()
    return float((1 - (1 - p) ** batch).sum())


class Diversity(TypedDict):
    """plan_metrics.diversity(): label diversity of a plan view's batches."""

    batch: int
    distinct_mean: float
    distinct_iid: float
    #: distinct labels per batch / the i.i.d. expectation.
    diversity: float
    #: How much label counts vary between batches, as a multiple of i.i.d. draws' (None: one label).
    spread: float | None
    #: "plan" (the plan's intended label distribution) or "window" (the viewed labels, when none is
    #: known: a window that misses labels still scores high).
    baseline: str
    #: Labels the plan intends to use that no viewed batch holds (None with the "window" baseline).
    missing_labels: int | None
    top_share_p95: float
    next_overlap: float
    pair_recurrence: float | None
    pair_recurrence_iid: float | None
    coverage: float | None
    distinct_per_step: NDArray
    step: NDArray


def diversity(
    view: "PlanView", intended: NDArray | None = None, groups: NDArray | None = None
) -> Diversity:
    """Per-batch diversity of the samples' groups against i.i.d. sampling, and its structure.

    The structure is temporal and cross-epoch.
    `groups`: each viewed sample's group (a category attribute's code per sample); None means its
    label.
    `intended`: each group's expected uses per epoch under the plan (`Pipeline._distribution()`),
    the distribution the i.i.d. expectation draws from; None falls back to the viewed samples' own
    groups.

    Returns scalar metrics plus per-step arrays ("distinct_per_step", "step")."""
    sm = view.samples
    steps = np.asarray(sm["step"])
    if groups is None and "label" not in sm:
        raise ValueError("diversity: the dataset has no labels; name a column with by=")
    labels = np.asarray(sm["label"] if groups is None else groups)
    rows = np.asarray(sm["row"])
    epochs = np.asarray(sm["epoch"])
    order = np.argsort(steps, kind="stable")
    steps, labels, rows, epochs = steps[order], labels[order], rows[order], epochs[order]
    uniq_steps, start = np.unique(steps, return_index=True)
    bounds = list(start) + [len(steps)]
    # Compare with the plan's intended label frequencies, else the viewed samples' own.
    missing: int | None = None
    if intended is not None and np.asarray(intended).sum() > 0:
        want = np.asarray(intended, np.float64)
        freq = want[want > 0]
        seen = np.unique(labels[labels >= 0])
        missing = int(np.setdiff1d(np.nonzero(want > 0)[0], seen).size)
    else:
        freq = np.unique(labels, return_counts=True)[1].astype(np.float64)
        want = freq
    codes = labels if missing is not None else np.unique(labels, return_inverse=True)[1]
    ratio = spread(np.asarray(codes, np.int64), np.asarray(steps, np.int64), want)[0]
    batch = int(np.median(np.diff(np.asarray(bounds))))
    exp = expected_distinct(freq.astype(float), batch)
    distinct = np.empty(len(uniq_steps))
    top_share = np.empty(len(uniq_steps))
    sets: list[set[int]] = []
    for i in range(len(uniq_steps)):
        l = labels[bounds[i] : bounds[i + 1]]
        u, c = np.unique(l, return_counts=True)
        distinct[i] = len(u)
        top_share[i] = c.max() / len(l)
        sets.append(set(u.tolist()))
    # Neighbouring batches sharing labels (fraction of a batch's labels also in the next), vs i.i.d.
    overlap = np.array(
        [len(sets[i] & sets[i + 1]) / max(len(sets[i]), 1) for i in range(len(sets) - 1)]
    )
    # Cross-epoch pair recurrence: of row pairs sharing a batch in epoch e, the share that share
    # one again in epoch e + 1 (i.i.d. ~ batch / rows). Sampled over 4,000 rows.
    rng = np.random.default_rng(0)
    ue = np.unique(epochs)
    recur: float | None = None
    recur_iid: float | None = None
    if len(ue) >= 2:
        n_rows = view.epoch_samples
        probe = rng.choice(np.unique(rows), size=min(4000, len(np.unique(rows))), replace=False)
        rec: list[float] = []

        def first_steps(e: int) -> tuple[NDArray, NDArray]:
            """The probe rows used in epoch `e` and each one's first-use step, sorted by row."""
            m = (epochs == e) & np.isin(rows, probe)
            r, i = np.unique(rows[m], return_index=True)
            return r, steps[m][i]

        def same_batch_pairs(*keys: NDArray) -> int:
            """Pairs of rows with equal keys: sum over groups of n * (n - 1) / 2."""
            _, n = np.unique(np.stack(keys, 1), axis=0, return_counts=True)
            return int((n * (n - 1) // 2).sum())

        for e0, e1 in zip(ue[:-1], ue[1:]):
            # (counted, not enumerated: pairs grow as the batch squared)
            r0, s0 = first_steps(e0)
            r1, s1 = first_steps(e1)
            both, i0, i1 = np.intersect1d(r0, r1, assume_unique=True, return_indices=True)
            if len(both) < 2:
                continue
            together = same_batch_pairs(s0[i0])
            if together:
                rec.append(same_batch_pairs(s0[i0], s1[i1]) / together)
        recur = float(np.mean(rec)) if rec else None
        recur_iid = batch / n_rows
    # Coverage: share of rows used at least once per epoch, and uses per row.
    cov: list[float] = []
    for e in ue:
        m = epochs == e
        # Complete epochs only.
        if m.sum() >= 0.98 * view.epoch_samples:
            cov.append(len(np.unique(rows[m])) / view.epoch_samples)
    return {
        "batch": batch,
        "distinct_mean": float(distinct.mean()),
        "distinct_iid": float(exp),
        "diversity": float(distinct.mean() / exp),
        "spread": None if math.isnan(ratio) else math.sqrt(max(ratio, 0)),
        "baseline": "window" if missing is None else "plan",
        "missing_labels": missing,
        "top_share_p95": float(np.percentile(top_share, 95)),
        "next_overlap": float(overlap.mean()) if len(overlap) else 0.0,
        "pair_recurrence": recur,
        "pair_recurrence_iid": recur_iid if recur is not None else None,
        "coverage": float(np.mean(cov)) if cov else None,
        "distinct_per_step": distinct,
        "step": uniq_steps,
    }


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


def diversity_across(
    pipe: "Pipeline", windows: int = 8, steps: int = 50, epochs: int = 2, by: str | None = None
) -> Across:
    """Diversity of a plan's batches in windows spread through its first epochs and its ranks.

    The windows cover the first `epochs` epochs. One window of `steps` steps measures only where it
    is: a plan can mix well at its start and cluster later, or on another rank. The windows start
    evenly through each epoch, one straddles each epoch boundary, and they take the ranks of a
    data-parallel plan in turn. Each is compared with the plan's intended distribution of `by`
    (`Pipeline._distribution`): a category attribute, such as a camera or source, or `None` for the
    attribute the plan's batch rule groups by, else the label.

    Raises:
        ValueError: `by` is not a category attribute of the dataset, or there are no labels."""
    from dataclasses import replace

    dist = pipe._distribution(by)
    codes, intended = (None, None) if dist is None else dist
    world = pipe.plan.world_size
    # (epoch, first step).
    starts: list[tuple[int, int]] = []
    per = max(1, windows // max(epochs, 1))
    for e in range(epochs):
        a, b = pipe._epoch_bounds(e)
        span = max(b - a - steps, 0)
        starts += [(e, a + span * i // max(per - 1, 1)) for i in range(per)]
        if e + 1 < epochs:
            # Across the epoch boundary.
            starts.append((e, max(a, b - steps // 2)))
    out: list[Window] = []
    gaps: list[int] = []
    for i, (e, s0) in enumerate(starts):
        rank = i % world
        p = (
            pipe
            if world == 1
            else replace(pipe, plan=replace(pipe.plan, world_size=world, rank=rank))
        )
        v = p._view(steps=steps, start=s0)
        rows = np.asarray(v.samples["row"], np.int64)
        if not len(rows):
            continue
        d = diversity(v, intended, None if codes is None else codes[rows])
        out.append(
            {
                "epoch": e,
                "rank": rank,
                "start": int(s0),
                "diversity": d["diversity"],
                "spread": d["spread"],
                "missing": d["missing_labels"],
            }
        )
        st = np.asarray(v.samples["step"], np.int64)
        order = np.lexsort((st, rows))
        r, t = rows[order], st[order]
        same = r[1:] == r[:-1]
        gaps += (t[1:] - t[:-1])[same].tolist()
    divs = [w["diversity"] for w in out]
    spreads = [w["spread"] for w in out if w["spread"] is not None]
    missing = [w["missing"] for w in out if w["missing"] is not None]
    attr = (
        by
        if by is not None
        else (
            pipe.plan.rule.attr
            if pipe.plan.rule is not None and pipe.plan.rule.attr is not None
            else "label"
        )
    )
    return {
        "by": attr,
        "baseline": "plan" if intended is not None else "window",
        "windows": out,
        "diversity_min": float(min(divs)) if divs else float("nan"),
        "diversity_median": float(np.median(divs)) if divs else float("nan"),
        "spread_max": max(spreads) if spreads else None,
        "spread_median": float(np.median(spreads)) if spreads else None,
        "missing_max": max(missing) if missing else None,
        "repeat_steps_min": min(gaps) if gaps else None,
        "repeat_steps_median": float(np.median(gaps)) if gaps else None,
    }
