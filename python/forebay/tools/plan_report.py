r"""A standard HTML report comparing sampling strategies for one pipeline.

What each does to the
labels over N epochs (diversity, clustering, pattern reuse) against what it costs to read.

Everything comes from the deterministic plan (plan_view: no data is read, no GPU is needed), so
the report shows the batches training will actually see.

    from forebay.tools.plan_report import compare, DEFAULT_STRATEGIES
    compare(pipe, DEFAULT_STRATEGIES, epochs=3, html_path="plan_report.html")

    python -m forebay.tools.plan_report DATASET_DIR [--batch 256] [--epochs 3] \
        [--html-path plan_report.html] \
        [--endpoint URL] [--latency-ms 25] [--bandwidth-gbps 1] [--concurrency 64] \
        [--decode-ms 0.8 --decode-threads 10]

Metrics (per strategy):
- diversity: distinct labels per batch / the expectation for i.i.d. draws (1.0 = a true shuffle).
- spread: how much the counts of each label vary between batches, as a multiple of i.i.d. draws'.
- largest class share: the p95 over batches of the most frequent label's share of a batch.
- pair recurrence: of row pairs that share a batch in one epoch, the share that share one again
  next epoch, relative to the global shuffle (pattern reuse across epochs).
- GETs per 1,000 samples and the predicted samples/s (PlanView.estimate with the storage model).
"""

from __future__ import annotations

import argparse
import html
import json
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, TypeAlias, TypedDict

import numpy as np

from forebay import StorageWindow
from forebay.options import Blocks, Runs, Shuffle, Verdict
from forebay.quality import PlanQuality, quality
from forebay.spec import Distinct
from forebay.tools.plan_metrics import diversity

if TYPE_CHECKING:
    from forebay import Pipeline

#: One strategy's results, built in compare().
_Row: TypeAlias = dict[str, Any]


class StorageModel(TypedDict, total=False):
    """The storage model for `compare(storage=)`.

    `PlanView.estimate`'s latency, bandwidth and concurrency. A missing or `None` field takes the
    source's default."""

    latency_ms: float | None
    bandwidth_gbps: float | None
    concurrency: int | None


#: The name of the pipeline's own plan in a report.
YOURS = "your plan"

#: Plan field overrides per strategy name.
DEFAULT_STRATEGIES: dict[str, dict[str, Any]] = {
    "global shuffle": {"shuffle": Shuffle.GLOBAL, "window": None},
    "runs:16": {"shuffle": Runs(16)},
    "runs:64": {"shuffle": Runs(64)},
    "block:64,16": {"shuffle": Blocks(64, 16)},
    "window, 16 MB blocks": {"window": StorageWindow(reuse=1, block_mb=16)},
    "window, 2 MB blocks": {"window": StorageWindow(reuse=1, block_mb=2)},
    "window + distinct, 16 MB": {"window": StorageWindow(reuse=1, block_mb=16), "rule": Distinct()},
    "window + distinct, 2 MB": {"window": StorageWindow(reuse=1, block_mb=2), "rule": Distinct()},
}

# Palette: one series hue, a de-emphasis gray and the blue ramp.
CSS = """
.viz-root { color-scheme: light; --surface-1:#fcfcfb; --page:#f9f9f7; --text-primary:#0b0b0b;
  --text-secondary:#52514e; --muted:#898781; --grid:#e1e0d9; --axis:#c3c2b7; --series-1:#2a78d6;
  --deemph:#c3c2b7; --ring:#fcfcfb; --border:rgba(11,11,11,0.10);
  --ramp-0:#f0efec; --ramp-1:#cde2fb; --ramp-2:#86b6ef; --ramp-3:#3987e5; --ramp-4:#1c5cab; \
--ramp-5:#0d366b; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .viz-root {
  color-scheme: dark; --surface-1:#1a1a19; --page:#0d0d0d; --text-primary:#f0efec; \
--text-secondary:#c3c2b7;
  --muted:#898781; --grid:#2c2c2a; --axis:#383835; --series-1:#3987e5; --deemph:#52514e; \
--ring:#1a1a19;
  --border:rgba(255,255,255,0.10);
  --ramp-0:#242422; --ramp-1:#104281; --ramp-2:#1c5cab; --ramp-3:#3987e5; --ramp-4:#86b6ef; \
--ramp-5:#cde2fb; } }
:root[data-theme="dark"] .viz-root { color-scheme: dark; --surface-1:#1a1a19; --page:#0d0d0d;
  --text-primary:#f0efec; --text-secondary:#c3c2b7; --muted:#898781; --grid:#2c2c2a; --axis:#383835;
  --series-1:#3987e5; --deemph:#52514e; --ring:#1a1a19; --border:rgba(255,255,255,0.10);
  --ramp-0:#242422; --ramp-1:#104281; --ramp-2:#1c5cab; --ramp-3:#3987e5; --ramp-4:#86b6ef; \
--ramp-5:#cde2fb; }
body { margin:0; background:var(--page); }
.viz-root { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; \
color:var(--text-primary);
  background:var(--page); padding:24px; max-width:980px; margin:0 auto; }
h1 { font-size:22px; font-weight:600; margin:0 0 4px; } h2 { font-size:16px; font-weight:600; \
margin:32px 0 4px; }
p.sub, p.note { color:var(--text-secondary); font-size:15px; margin:4px 0 14px; line-height:1.6; }
p.lead { color:var(--text-primary); font-size:16px; line-height:1.6; margin:6px 0 4px; }
p.src { color:var(--muted); font-size:13px; margin:0 0 18px; overflow-wrap:anywhere; }
.callout { background:var(--surface-1); border:1px solid var(--border); border-radius:8px; \
padding:14px 18px;
  margin:16px 0 4px; }
.callout h3 { font-size:15px; font-weight:600; margin:0 0 6px; }
.callout p { font-size:15px; line-height:1.6; color:var(--text-secondary); margin:0 0 6px; }
dl.defs { font-size:14px; line-height:1.55; color:var(--text-secondary); margin:12px 0 0; }
dl.defs dt { font-weight:600; color:var(--text-primary); margin-top:10px; }
dl.defs dd { margin:2px 0 0; }
.card { background:var(--surface-1); border:1px solid var(--border); border-radius:8px; \
padding:16px; margin:8px 0; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit, minmax(180px, 1fr)); gap:12px; }
.card { overflow-x:auto; } svg.wide { min-width:720px; }
.tile { background:var(--surface-1); border:1px solid var(--border); border-radius:8px; \
padding:12px 16px; }
.tile .label { color:var(--text-secondary); font-size:12px; } .tile .value { font-size:22px; \
font-weight:600; margin-top:2px; }
svg text { font-family: inherit; } .axis text, .tick { fill:var(--muted); font-size:11px; }
.lbl { fill:var(--text-secondary); font-size:12px; } .lbl-strong { fill:var(--text-primary); \
font-size:12px; font-weight:600; }
.grid line { stroke:var(--grid); stroke-width:1; } .baseline { stroke:var(--axis); stroke-width:1; }
.ref { stroke:var(--muted); stroke-width:1; }
[data-tip]:hover, [data-tip]:focus { opacity:0.8; outline:none; }
.legend { display:flex; gap:16px; flex-wrap:wrap; font-size:13px; color:var(--text-secondary); \
margin:4px 0 8px; align-items:center; }
.sw { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; \
vertical-align:-1px; }
.multiples { display:grid; grid-template-columns:repeat(auto-fill, minmax(330px, 1fr)); gap:12px; }
.multiples .card { margin:0; } .panel-title { font-size:13px; font-weight:600; margin-bottom:4px; }
table { border-collapse:collapse; font-size:12px; width:100%; }
th, td { text-align:right; padding:6px 8px; border-bottom:1px solid var(--grid); \
font-variant-numeric:tabular-nums; }
th { color:var(--text-secondary); font-weight:600; } th:first-child, td:first-child { \
text-align:left; }
table.words { font-size:14px; } \
table.words td:nth-child(2) { white-space:nowrap; } \
table.words th, table.words td { text-align:left; \
vertical-align:top; }
#tip { position:fixed; pointer-events:none; background:var(--surface-1); border:1px solid \
var(--border);
  border-radius:6px; padding:6px 8px; font-size:12px; color:var(--text-primary); box-shadow:0 2px \
8px rgba(0,0,0,0.12);
  display:none; max-width:280px; white-space:pre-line; z-index:10; }
.toggle { float:right; font-size:12px; color:var(--text-secondary); background:none; border:1px \
solid var(--border);
  border-radius:6px; padding:4px 8px; cursor:pointer; }
"""

JS = """
const tip = document.getElementById('tip');
function show(e) { const t = e.currentTarget.getAttribute('data-tip'); if (!t) return;
  tip.textContent = t; tip.style.display = 'block'; move(e); }
function move(e) { const r = e.currentTarget.getBoundingClientRect();
  const x = (e.clientX !== undefined && e.clientX) ? e.clientX : r.right;
  const y = (e.clientY !== undefined && e.clientY) ? e.clientY : r.top;
  tip.style.left = Math.min(x + 14, window.innerWidth - 300) + 'px'; tip.style.top = (y + 14) + \
'px'; }
function hide() { tip.style.display = 'none'; }
document.querySelectorAll('[data-tip]').forEach(el => { el.setAttribute('tabindex', '0');
  el.addEventListener('pointerenter', show); el.addEventListener('pointermove', move);
  el.addEventListener('pointerleave', hide); el.addEventListener('focus', show); \
el.addEventListener('blur', hide); });
const tb = document.getElementById('theme');
if (tb) tb.addEventListener('click', () => { const r = document.documentElement;
  const dark = r.getAttribute('data-theme') === 'dark' ||
    (!r.getAttribute('data-theme') && window.matchMedia('(prefers-color-scheme: dark)').matches);
  r.setAttribute('data-theme', dark ? 'light' : 'dark'); });
"""


def _e(s: object) -> str:
    return html.escape(str(s), quote=True)


def _fmt(x: int | float | None, d: int = 2) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, float) and (math.isinf(x) or math.isnan(x)):
        return "n/a"
    if abs(x) >= 10000:
        return f"{x / 1000:.1f}K"
    if abs(x) >= 100:
        return f"{x:,.0f}"
    return f"{x:.{d}f}"


def _ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    span = hi - lo
    if span <= 0 or not math.isfinite(span):
        return [lo]
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=10 * mag)
    t = math.ceil(lo / step) * step
    out: list[float] = []
    while t <= hi + 1e-9:
        out.append(round(t, 10))
        t += step
    return out


def _scatter(rows: Sequence[_Row]) -> str:
    """Efficiency (predicted samples/s) vs diversity, one point per strategy.

    The frontier in the
    series hue, dominated strategies in gray."""
    W, H, L, R, T, B = 1060, 420, 64, 210, 16, 44
    xs: list[float] = [r["sps"] for r in rows]
    if not all(map(math.isfinite, xs)):
        return "<p>These plans read no files, so there is no speed to compare.</p>"
    ys: list[float] = [r["div"]["diversity"] for r in rows]
    xmax: float = max(xs) * 1.12
    ymax: float = max(1.15, max(ys) * 1.08)

    def X(v: float) -> float:
        return L + (v / xmax) * (W - L - R)

    def Y(v: float) -> float:
        return T + (1 - v / ymax) * (H - T - B)

    front: list[bool] = []
    for i, r in enumerate(rows):
        dominated = any(
            (xs[j] >= xs[i] and ys[j] >= ys[i]) and (xs[j] > xs[i] or ys[j] > ys[i])
            for j in range(len(rows))
        )
        front.append(not dominated)
    out = [
        f'<svg class="wide" viewBox="0 0 {W} {H}" width="100%" role="img" '
        'aria-label="Predicted throughput against label diversity per strategy">'
    ]
    out.append('<g class="grid">')
    for t in _ticks(0, ymax):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>')
    out.append("</g>")
    for t in _ticks(0, xmax):
        out.append(
            f'<text class="tick" x="{X(t):.1f}" y="{H - B + 16}" text-anchor="middle">'
            f"{_e(_fmt(t, 0))}</text>"
        )
    for t in _ticks(0, ymax):
        out.append(
            f'<text class="tick" x="{L - 8}" y="{Y(t) + 4:.1f}" text-anchor="end">{t:.2g}</text>'
        )
    out.append(f'<line class="baseline" x1="{L}" x2="{W - R}" y1="{H - B}" y2="{H - B}"/>')
    out.append(f'<line class="ref" x1="{L}" x2="{W - R}" y1="{Y(1):.1f}" y2="{Y(1):.1f}"/>')
    out.append(f'<text class="tick" x="{L + 6}" y="{Y(1) - 6:.1f}">true shuffle = 1.0</text>')
    out.append(
        f'<text class="tick" x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">'
        "estimated images per second</text>"
    )
    out.append(
        f'<text class="tick" x="14" y="{(T + H - B) / 2}" '
        f'transform="rotate(-90 14 {(T + H - B) / 2})" text-anchor="middle">'
        "label diversity (1.0 = true shuffle)</text>"
    )
    # Labels: place to the right; nudge to avoid overlaps.
    placed: list[tuple[float, float]] = []
    order = sorted(range(len(rows)), key=lambda i: Y(ys[i]))
    for i in order:
        x, y = X(xs[i]), Y(ys[i])
        # Above the dot, clear of the reference line through it.
        ly = y - 8
        for px, py in placed:
            if abs(ly - py) < 15 and abs(x - px) < 230:
                ly = py + 15
        placed.append((x, ly))
        r = rows[i]
        tipt = (
            f"{r['name']}\nabout {_fmt(r['sps'], 0)} images per second "
            f"(limited by {r['binding']})\n"
            f"label diversity {ys[i]:.2f}\n"
            f"most common label: up to {100 * r['div']['top_share_p95']:.0f}% of a batch\n"
            f"{_fmt(r['gets_k'], 1)} requests per 1,000 images"
        )
        color = "var(--series-1)" if front[i] else "var(--deemph)"
        out.append(
            f'<g data-tip="{_e(tipt)}">'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="14" fill="transparent"/>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" '
            'stroke="var(--ring)" stroke-width="2"/></g>'
        )
        out.append(
            f'<text class="{"lbl-strong" if front[i] else "lbl"}" x="{x + 10:.1f}" y="{ly:.1f}">'
            f"{_e(r['name'])}</text>"
        )
    out.append("</svg>")
    legend = (
        '<div class="legend"><span><span class="sw" style="background:var(--series-1)"></span>'
        "best trade-off"
        '</span><span><span class="sw" style="background:var(--deemph)"></span>'
        "another strategy is faster and "
        "more varied</span></div>"
    )
    return legend + "".join(out)


def _bars(
    rows: Sequence[_Row], key: str, fmt: Callable[[float], str], unit: str, title: str
) -> str:
    """Ranked horizontal bars, one hue; value at the tip."""
    rs = sorted(rows, key=lambda r: -r[key])
    W, L, R, bh, gap = 1060, 210, 110, 16, 12
    H = len(rs) * (bh + gap) + 8
    vmax = max(r[key] for r in rs) or 1
    out = [
        f'<svg class="wide" viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{_e(title)}">'
    ]
    for i, r in enumerate(rs):
        y = 4 + i * (bh + gap)
        w = max(2.0, (r[key] / vmax) * (W - L - R))
        x0 = L
        # 4px rounded data end, square at the baseline.
        rr = min(4, w / 2)
        path = (
            f"M{x0},{y} H{x0 + w - rr} Q{x0 + w},{y} {x0 + w},{y + rr} V{y + bh - rr} "
            f"Q{x0 + w},{y + bh} {x0 + w - rr},{y + bh} H{x0} Z"
        )
        out.append(
            f'<text class="lbl" x="{L - 10}" y="{y + bh - 4}" text-anchor="end">'
            f"{_e(r['name'])}</text>"
        )
        out.append(
            f'<path d="{path}" fill="var(--series-1)" '
            f'data-tip="{_e(r["name"] + chr(10) + fmt(r[key]) + " " + unit)}"/>'
        )
        out.append(
            f'<text class="lbl" x="{x0 + w + 8:.1f}" y="{y + bh - 4}">{_e(fmt(r[key]))}</text>'
        )
    out.append(f'<line class="baseline" x1="{L}" x2="{L}" y1="0" y2="{H}"/></svg>')
    return "".join(out)


def _multiples(rows: Sequence[_Row], epoch_steps: Sequence[int]) -> str:
    """Distinct labels per batch over the viewed steps, one panel per strategy, one y-scale."""
    W, H, L, R, T, B = 330, 130, 34, 8, 8, 22
    ymax: float = (
        max(
            max(r["div"]["distinct_per_step"].max() for r in rows),
            max(r["div"]["distinct_iid"] for r in rows),
        )
        * 1.08
    )
    cards: list[str] = []
    for r in rows:
        d = r["div"]["distinct_per_step"]
        n = len(d)
        bins = min(n, 300)
        edges = np.linspace(0, n, bins + 1).astype(int)
        vals = np.array([d[edges[i] : edges[i + 1]].mean() for i in range(bins)])

        def X(i: float) -> float:
            return L + i / max(bins - 1, 1) * (W - L - R)

        def Y(v: float) -> float:
            return T + (1 - v / ymax) * (H - T - B)

        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
        exp = r["div"]["distinct_iid"]
        parts = [
            f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" '
            f'aria-label="distinct labels per batch, {_e(r["name"])}">'
        ]
        parts.append('<g class="grid">')
        for t in _ticks(0, ymax, 3):
            parts.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>')
            parts.append(
                f'<text class="tick" x="{L - 6}" y="{Y(t) + 4:.1f}" text-anchor="end">'
                f"{t:.0f}</text>"
            )
        parts.append("</g>")
        for e in range(1, len(epoch_steps)):
            xe = L + (sum(epoch_steps[:e]) / n) * (W - L - R)
            if xe < W - R:
                parts.append(
                    f'<line class="baseline" x1="{xe:.1f}" x2="{xe:.1f}" y1="{T}" y2="{H - B}"/>'
                )
                parts.append(
                    f'<text class="tick" x="{xe + 3:.1f}" y="{T + 10}">epoch {e + 1}</text>'
                )
        parts.append(
            f'<line class="ref" x1="{L}" x2="{W - R}" y1="{Y(exp):.1f}" y2="{Y(exp):.1f}"/>'
        )
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="var(--series-1)" stroke-width="2" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )
        tipt = (
            f"{r['name']}\non average {r['div']['distinct_mean']:.0f} different labels "
            f"per batch of {r['div']['batch']}\n"
            f"a true shuffle gives {exp:.0f} (gray line)"
        )
        parts.append(
            f'<rect x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}" fill="transparent" '
            f'data-tip="{_e(tipt)}"/>'
        )
        parts.append(
            f'<text class="tick" x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">'
            "step</text></svg>"
        )
        cards.append(
            f'<div class="card"><div class="panel-title">{_e(r["name"])}</div>'
            f"{''.join(parts)}</div>"
        )
    return f'<div class="multiples">{"".join(cards)}</div>'


def _heatmaps(
    rows: Sequence[_Row], names: Collection[str], label_bins: int = 40, step_bins: int = 120
) -> str:
    """Label bins (rows, in label-id order) x step bins.

    How many samples of each label range each
    stretch of training sees. A true shuffle is an even wash; clustered strategies show blocks."""
    sel = [r for r in rows if r["name"] in names]
    if not sel:
        return ""
    cards: list[str] = []
    for r in sel:
        steps = np.asarray(r["view"].samples["step"])
        labels = r["groups"]
        s0, s1 = steps.min(), steps.max() + 1
        lmin, lmax = labels.min(), labels.max() + 1
        sb = ((steps - s0) * step_bins // max(s1 - s0, 1)).clip(0, step_bins - 1)
        lb = ((labels - lmin) * label_bins // max(lmax - lmin, 1)).clip(0, label_bins - 1)
        grid = np.zeros((label_bins, step_bins))
        np.add.at(grid, (lb, sb), 1)
        exp = grid.mean()
        W, H, L, T, B = 330, 170, 34, 6, 22
        cw, ch = (W - L - 4) / step_bins, (H - T - B) / label_bins
        ramp = [
            "var(--ramp-0)",
            "var(--ramp-1)",
            "var(--ramp-2)",
            "var(--ramp-3)",
            "var(--ramp-4)",
            "var(--ramp-5)",
        ]
        # Ratio to the even wash, bucketed: <0.5, <0.8, <1.25, <2, <4, >=4.
        cuts = [0.5, 0.8, 1.25, 2.0, 4.0]
        parts = [
            f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" '
            f'aria-label="label x step heatmap, {_e(r["name"])}">'
        ]
        for i in range(label_bins):
            for j in range(step_bins):
                v = grid[i, j] / exp if exp else 0
                k = sum(v >= c for c in cuts)
                parts.append(
                    f'<rect x="{L + j * cw:.2f}" y="{T + i * ch:.2f}" width="{cw + 0.05:.2f}" '
                    f'height="{ch + 0.05:.2f}" fill="{ramp[k]}"/>'
                )
        parts.append(
            f'<rect x="{L}" y="{T}" width="{W - L - 4}" height="{H - T - B}" fill="transparent" '
            f'data-tip="{
                _e(
                    r["name"]
                    + chr(10)
                    + "rows: ranges of labels; columns: stretches of steps"
                    + chr(10)
                    + "darker: this label range is seen more often than usual here"
                )
            }"/>'
        )
        parts.append(f'<text class="tick" x="{L - 6}" y="{T + 8}" text-anchor="end">{lmin}</text>')
        parts.append(
            f'<text class="tick" x="{L - 6}" y="{H - B}" text-anchor="end">{lmax - 1}</text>'
        )
        parts.append(
            f'<text class="tick" x="{(L + W) / 2}" y="{H - 6}" text-anchor="middle">'
            f"step {s0}-{s1 - 1}</text></svg>"
        )
        cards.append(
            f'<div class="card"><div class="panel-title">{_e(r["name"])}</div>'
            f"{''.join(parts)}</div>"
        )
    leg = (
        '<div class="legend">how often, compared with an even spread:'
        + "".join(
            f'<span><span class="sw" style="border-radius:2px;background:var(--ramp-{k})"></span>'
            f"{t}</span>"
            for k, t in enumerate(["< 0.5x", "0.5-0.8x", "0.8-1.25x", "1.25-2x", "2-4x", ">= 4x"])
        )
        + "</div>"
    )
    return leg + f'<div class="multiples">{"".join(cards)}</div>'


def _table(rows: Sequence[_Row], base: float | None) -> str:
    head = [
        "Strategy",
        "Images/s (est.)",
        "Limited by",
        "Requests per 1,000 images",
        "MB per request",
        "Diversity",
        "Spread",
        "Largest class p95",
        "Pair recurrence",
        "Well-formed",
        "Coverage",
    ]
    out = [
        "<table><thead><tr>" + "".join(f"<th>{_e(h)}</th>" for h in head) + "</tr></thead><tbody>"
    ]
    for r in rows:
        d = r["div"]
        rec = d["pair_recurrence"] / base if d["pair_recurrence"] and base else None
        cells = [
            r["name"],
            _fmt(r["sps"], 0),
            r["binding"],
            _fmt(r["gets_k"], 1),
            _fmt(r["mb_get"], 2),
            f"{d['diversity']:.3f}",
            _fmt(d["spread"], 1) + ("x" if d["spread"] is not None else ""),
            f"{100 * d['top_share_p95']:.1f}%",
            _fmt(rec, 1) + ("x" if rec else ""),
            f"{100 * r['well_formed']:.1f}%",
            _fmt(d["coverage"], 3),
        ]
        out.append("<tr>" + "".join(f"<td>{_e(c)}</td>" for c in cells) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def _quality_table(q: PlanQuality) -> str:
    words = {
        Verdict.OK: "&#10003; good",
        Verdict.NOTE: "&#8226; note",
        Verdict.POOR: "&#10007; poor",
    }
    out = ['<table class="words"><thead><tr><th>Property</th><th>Result</th><th>What it means</th>']
    out.append("</tr></thead><tbody>")
    for m in q:
        fix = f"<br><strong>Fix:</strong> {_e(m.fix)}" if m.fix else ""
        out.append(
            f"<tr><td>{_e(m.name)}</td><td>{words[m.verdict]}</td><td>{_e(m.detail)}{fix}</td></tr>"
        )
    return "".join([*out, "</tbody></table>"])


def _apply(pipe: "Pipeline", overrides: Mapping[str, Any]) -> "Pipeline":
    return replace(pipe, plan=replace(pipe.plan, **overrides))


def compare(
    pipe: "Pipeline",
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
            `{"window": forebay.StorageWindow(reuse=4), "rule": forebay.Distinct()}`. `None` uses
            `DEFAULT_STRATEGIES`, without those that cannot hold the plan's batch rule.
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
    if strategies is None:
        # A batch rule is chosen from a window's pool.
        strategies = {
            k: v
            for k, v in DEFAULT_STRATEGIES.items()
            if pipe.plan.rule is None or v.get("window") is not None
        }
    strategies = {YOURS: {}, **{k: v for k, v in strategies.items() if k != YOURS}}
    storage = storage or {}
    first = pipe._view(steps=1)
    n = first.epoch_samples
    batch = pipe.plan.local_batch_size
    spe = -(-n // batch)
    steps = epochs * spe
    rows: list[_Row] = []
    for name, ov in strategies.items():
        p = _apply(pipe, ov)
        v = p._view(steps=steps)
        dist = p._distribution()
        rows_of = np.asarray(v.samples["row"], np.int64)
        # Without labels every sample is of one group.
        groups = np.zeros(len(rows_of), np.int64) if dist is None else dist[0][rows_of]
        d = diversity(v, None if dist is None else dist[1], groups)
        s = v.summary()
        e = v.estimate(
            decode_ms_per_sample=decode_ms_per_sample, decode_threads=decode_threads, **storage
        )
        wf = np.asarray(
            v.steps.get("well_formed", np.ones(len(v.steps["step"]), bool)), bool
        ).mean()
        rows.append(
            {
                "name": name,
                "view": v,
                "groups": groups,
                "div": d,
                "sps": e["samples_per_s"],
                "binding": e["binding"],
                "gets_k": 1000 * s["gets_per_sample"],
                "mb_get": s["mb_per_get"],
                "well_formed": float(wf),
                "model": e["model"],
            }
        )
    base = (
        next((r["div"]["pair_recurrence"] for r in rows if r["name"] == "global shuffle"), None)
        or rows[0]["div"]["pair_recurrence"]
    )
    for r in rows:
        r["recur_x"] = (r["div"]["pair_recurrence"] / base) if base else 0.0
    labels = None if pipe._distribution() is None else rows[0]["groups"]
    same: tuple[float, float] | None = None
    try:
        args, kw = pipe._image_args(gpu=False)
        from forebay import _forebay

        rp = _forebay.ImagePlanner(*args, **kw).read_plan(1)
        same = (rp["adjacent_same_label_ppm"] / 1e4, rp["chance_same_label_ppm"] / 1e4)
    except Exception:
        pass
    if heatmaps:
        heat = tuple(heatmaps)
    else:
        least = (
            min(rows[1:], key=lambda r: r["div"]["diversity"])["name"] if len(rows) > 1 else None
        )
        names = [rows[0]["name"], *([least] if least else [])]
        names += [r["name"] for r in rows if r["name"].startswith("window")][:4]
        heat = tuple(h for h in dict.fromkeys(names) if h)
    epoch_steps = [spe] * epochs
    model = rows[0]["model"]
    src = pipe.plan.dataset._root
    mixed = [r for r in rows if r["div"]["diversity"] >= 0.95 and (r["div"]["spread"] or 0) < 1.5]
    best = max(mixed, key=lambda r: r["sps"]) if mixed else None
    title = title or f"Sampling strategies for {src.rstrip('/').split('/')[-1]}"
    tiles = [
        ("Images", f"{n:,}"),
        ("Labels", f"{len(np.unique(labels)) if labels is not None else 'n/a'}"),
        ("Batch size", f"{batch}"),
        ("Epochs shown", f"{epochs} ({steps:,} steps)"),
        ("Fastest that mixes well", best["name"] if best else "none"),
    ]
    order_html = ""
    if same:
        if same[0] > same[1] + 10:
            order_html = (
                "<h3>This dataset is stored sorted by label</h3>"
                f"<p>{same[0]:.0f}% of neighbouring images share a label. "
                f"In a random order it would be about {same[1]:.1f}%.</p>"
                "<p>Strategies that read neighbouring images together will put many images "
                "of the same label in one batch. The charts below show how much.</p>"
            )
        else:
            order_html = (
                "<h3>This dataset is stored in random order</h3>"
                f"<p>{same[0]:.1f}% of neighbouring images share a label, "
                f"about what chance gives ({same[1]:.1f}%).</p>"
                "<p>Reading neighbouring images together therefore still mixes labels well. "
                "The cost shows up elsewhere: the same images end up in a batch together again "
                "in later epochs.</p>"
            )
    dec = (
        f"Decoding takes {model['decode_ms_per_sample']:g} ms per image, "
        f"on {model['decode_threads']} threads. "
        if model.get("decode_ms_per_sample")
        else "Decoding is not included. "
    )
    model_html = (
        "<p>How speed is estimated: each request to storage takes "
        f"{model['latency_ms']:g} ms, storage delivers {model['bandwidth_gbps']:g} GB/s, and up to "
        f"{model['concurrency']} requests run at once. {_e(dec)}</p>"
        "<p>These are estimates, not measurements. To check one, run the pipeline for a few "
        "hundred steps and call <code>pipe.explain()</code>.</p>"
    )
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" \
content="width=device-width, initial-scale=1">
<title>{_e(title)}</title><style>{CSS}</style></head><body><div class="viz-root">
{'<button class="toggle" id="theme" type="button">Light / dark</button>' if theme_toggle else ""}
<h1>{_e(title)}</h1>
<p class="lead">This page compares ways of sampling the same dataset. For each one it shows how \
varied the batches are, and how fast the data can be read.</p>
<p class="lead">Nothing was read to make it. Every number comes from forebay's plan, which fixes \
in advance exactly which images go into each batch.</p>
<p class="src">Dataset: {_e(src)}</p>
<div class="tiles">{
        "".join(
            f'<div class="tile"><div class="label">{_e(a)}</div>'
            f'<div class="value">{_e(b)}</div></div>'
            for a, b in tiles
        )
    }</div>
<h2>Is your plan well shuffled?</h2>
<p class="sub">Each property of your plan ({_e(repr(pipe.plan.shuffle))}), compared with a true \
shuffle.</p>
<div class="card">{_quality_table(quality(pipe, min(epochs, 2)))}</div>
{f'<div class="callout">{order_html}</div>' if order_html else ""}
<h2>Speed against label diversity</h2>
<p class="sub">Each dot is one strategy. Further right is faster. Higher up means more different \
labels in each batch.</p>
<p class="sub">A true shuffle scores 1.0. Blue dots are the best trade-offs: no other strategy is \
both faster and more varied. Hover a dot to see its numbers.</p>
<div class="card">{_scatter(rows)}</div>
<div class="callout">{model_html}</div>
<h2>Requests to storage</h2>
<p class="sub">Each request to object storage waits for a round trip. Fewer, larger requests make \
training from remote storage faster.</p>
<p class="sub">The bars show requests per 1,000 images.</p>
<div class="card">{
        _bars(
            rows,
            "gets_k",
            lambda v: _fmt(v, 1),
            "requests per 1,000 images",
            "requests per 1,000 images",
        )
    }</div>
<h2>Batches repeating across epochs</h2>
<p class="sub">Some strategies put the same images together again in the next epoch. The bars show \
how often that happens, compared with a global shuffle (1.0x).</p>
<p class="sub">For most models this matters little.</p>
<div class="card">{
        _bars(
            rows,
            "recur_x",
            lambda v: _fmt(v, 1) + "x",
            "times as often as a global shuffle",
            "batches repeating across epochs",
        )
    }</div>
<h2>Different labels in each batch</h2>
<p class="sub">Each panel follows one strategy through training. The blue line is the number of \
different labels in each batch. The gray line is what a true shuffle gives.</p>
<p class="sub">Vertical lines mark the start of each epoch. All panels use the same scale.</p>
{_multiples(rows, epoch_steps)}
<h2>When each label is seen</h2>
<p class="sub">Each row is a range of labels. Each column is a stretch of training steps.</p>
<p class="sub">A true shuffle looks like an even wash. Darker patches mean a label range is seen \
much more often than usual during that stretch.</p>
{_heatmaps(rows, heat)}
<h2>All numbers</h2>
<div class="card">{_table(rows, base)}</div>
<dl class="defs">
<dt>Diversity</dt><dd>The average number of different labels in a batch, divided by what a true \
shuffle gives. 1.0 matches a true shuffle.</dd>
<dt>Spread</dt><dd>How much the number of images of each label varies from batch to batch, \
compared with a true shuffle (1.0x). Large batches can hold every label and still be uneven: the \
spread shows it.</dd>
<dt>Largest class p95</dt><dd>How much of a batch its most common label takes up. This is the 95th \
percentile across batches.</dd>
<dt>Pair recurrence</dt><dd>How often two images that share a batch in one epoch share one again \
in the next, compared with a global shuffle. Measured on a sample of 4,000 images.</dd>
<dt>Well-formed</dt><dd>The share of batches that follow the batch rule, such as one image per \
label.</dd>
<dt>Coverage</dt><dd>The share of images used at least once in each full epoch.</dd>
</dl>
<div id="tip" role="tooltip"></div></div><script>{JS}</script></body></html>"""
    with open(html_path, "w") as f:
        f.write(doc)
    summary = {
        r["name"]: {
            k: (v if not isinstance(v, np.ndarray) else None)
            for k, v in r["div"].items()
            if k not in ("distinct_per_step", "step")
        }
        | {
            "samples_per_s": r["sps"],
            "binding": r["binding"],
            "gets_per_1000": r["gets_k"],
            "mb_per_get": r["mb_get"],
            "well_formed": r["well_formed"],
        }
        for r in rows
    }
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    import forebay

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("dataset_dir")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--html-path", default="plan_report.html")
    ap.add_argument("--endpoint", default=None)
    ap.add_argument("--latency-ms", type=float, default=None)
    ap.add_argument("--bandwidth-gbps", type=float, default=None)
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument("--decode-ms", type=float, default=None)
    ap.add_argument("--decode-threads", type=int, default=1)
    a = ap.parse_args(argv)
    plan = forebay.Plan(
        forebay.Dataset(a.dataset_dir, endpoint=a.endpoint), global_batch_size=a.batch
    )
    pipe = forebay.Pipeline(plan, forebay.Image()).transform(
        forebay.RandomResizedCrop(224), forebay.HFlip()
    )
    storage = StorageModel(
        latency_ms=a.latency_ms, bandwidth_gbps=a.bandwidth_gbps, concurrency=a.concurrency
    )
    res = compare(
        pipe,
        epochs=a.epochs,
        html_path=a.html_path,
        storage=storage,
        decode_ms_per_sample=a.decode_ms,
        decode_threads=a.decode_threads,
    )
    print(
        json.dumps(
            {
                k: {
                    kk: vv for kk, vv in v.items() if not isinstance(vv, float) or math.isfinite(vv)
                }
                for k, v in res.items()
            },
            indent=1,
            default=str,
        )[:2000]
    )
    print(f"-> {a.html_path}")


if __name__ == "__main__":
    main()
