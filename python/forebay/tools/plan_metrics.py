"""Sampling-quality and efficiency metrics of a PlanView (pure numpy; no data read)."""
from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import numpy as np

from forebay._typing import NDArray

if TYPE_CHECKING:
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
    top_share_p95: float
    next_overlap: float
    pair_recurrence: float | None
    pair_recurrence_iid: float | None
    coverage: float | None
    distinct_per_step: NDArray
    step: NDArray


def diversity(view: "PlanView", labels_all: NDArray | None = None) -> Diversity:
    """Per-batch label diversity against i.i.d. sampling, temporal and cross-epoch structure.

    Returns scalar metrics plus per-step arrays ("distinct_per_step", "step")."""
    sm = view.samples
    steps = np.asarray(sm["step"])
    labels = np.asarray(sm["label"])
    rows = np.asarray(sm["row"])
    epochs = np.asarray(sm["epoch"])
    order = np.argsort(steps, kind="stable")
    steps, labels, rows, epochs = steps[order], labels[order], rows[order], epochs[order]
    uniq_steps, start = np.unique(steps, return_index=True)
    bounds = list(start) + [len(steps)]
    # Label frequencies of the dataset (default: of the viewed samples).
    base = labels if labels_all is None else labels_all
    _, freq = np.unique(base, return_counts=True)
    batch = int(np.median(np.diff(bounds)))
    exp = expected_distinct(freq.astype(float), batch)
    distinct = np.empty(len(uniq_steps))
    top_share = np.empty(len(uniq_steps))
    sets: list[set[int]] = []
    for i in range(len(uniq_steps)):
        l = labels[bounds[i]:bounds[i + 1]]
        u, c = np.unique(l, return_counts=True)
        distinct[i] = len(u)
        top_share[i] = c.max() / len(l)
        sets.append(set(u.tolist()))
    # Neighbouring batches sharing labels (fraction of a batch's labels also in the next), vs i.i.d.
    overlap = np.array([len(sets[i] & sets[i + 1]) / max(len(sets[i]), 1) for i in range(len(sets) - 1)])
    # Cross-epoch pair recurrence: of row pairs that share a batch in epoch e, the share that share one
    # again in epoch e + 1 (i.i.d. ~ batch / rows). Sampled over 4,000 rows.
    rng = np.random.default_rng(0)
    ue = np.unique(epochs)
    recur: float | None = None
    recur_iid: float | None = None
    if len(ue) >= 2:
        n_rows = view.epoch_samples
        probe = rng.choice(np.unique(rows), size=min(4000, len(np.unique(rows))), replace=False)
        probe_set = set(probe.tolist())
        rec: list[float] = []
        for e0, e1 in zip(ue[:-1], ue[1:]):
            def pairs(e: int) -> set[tuple[int, int]]:
                m = epochs == e
                out: set[tuple[int, int]] = set()
                st, rw = steps[m], rows[m]
                by: dict[int, list[int]] = {}
                for s, r in zip(st.tolist(), rw.tolist()):
                    if r in probe_set:
                        by.setdefault(s, []).append(r)
                for v in by.values():
                    v = sorted(set(v))
                    out.update((a, b) for i, a in enumerate(v) for b in v[i + 1:])
                return out
            a, b = pairs(e0), pairs(e1)
            if a:
                rec.append(len(a & b) / len(a))
        recur = float(np.mean(rec)) if rec else None
        recur_iid = batch / n_rows
    # Coverage: share of rows used at least once per epoch, and uses per row.
    cov: list[float] = []
    for e in ue:
        m = epochs == e
        if m.sum() >= 0.98 * view.epoch_samples:  # complete epochs only
            cov.append(len(np.unique(rows[m])) / view.epoch_samples)
    return {
        "batch": batch,
        "distinct_mean": float(distinct.mean()),
        "distinct_iid": float(exp),
        "diversity": float(distinct.mean() / exp),
        "top_share_p95": float(np.percentile(top_share, 95)),
        "next_overlap": float(overlap.mean()) if len(overlap) else 0.0,
        "pair_recurrence": recur,
        "pair_recurrence_iid": recur_iid if recur is not None else None,
        "coverage": float(np.mean(cov)) if cov else None,
        "distinct_per_step": distinct,
        "step": uniq_steps,
    }
