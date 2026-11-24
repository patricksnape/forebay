"""A standard HTML report comparing sampling strategies for one pipeline: what each does to the
labels over N epochs (diversity, clustering, pattern reuse) against what it costs to read.

Everything comes from the deterministic plan (plan_view: no data is read, no GPU is needed), so
the report shows the batches training will actually see.

    from forebay.tools.plan_report import compare, DEFAULT_STRATEGIES
    compare(pipe, DEFAULT_STRATEGIES, epochs=3, out="plan_report.html")

    python -m forebay.tools.plan_report URI [--batch 256] [--epochs 3] [--out plan_report.html]
        [--endpoint URL] [--latency-ms 25] [--bandwidth-gbps 1] [--concurrency 64]
        [--decode-ms 0.8 --decode-threads 10]

Metrics (per strategy):
- diversity: distinct labels per batch / the expectation for i.i.d. draws (1.0 = a true shuffle).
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
from dataclasses import replace

import numpy as np

from forebay.tools.plan_metrics import diversity

DEFAULT_STRATEGIES = {
    "global shuffle": {},
    "runs:16": {"shuffle": "runs:16"},
    "runs:64": {"shuffle": "runs:64"},
    "block:64,16": {"shuffle": "block:64,16"},
    "window, 16 MB blocks": {"window": {"reuse": 1, "block_mb": 16}},
    "window, 2 MB blocks": {"window": {"reuse": 1, "block_mb": 2}},
    "window + distinct, 16 MB": {"window": {"reuse": 1, "block_mb": 16}, "rule": "distinct"},
    "window + distinct, 2 MB": {"window": {"reuse": 1, "block_mb": 2}, "rule": "distinct"},
}

# Reference palette (validated: forebay uses one series hue + a de-emphasis gray + the blue ramp).
CSS = """
.viz-root { color-scheme: light; --surface-1:#fcfcfb; --page:#f9f9f7; --text-primary:#0b0b0b;
  --text-secondary:#52514e; --muted:#898781; --grid:#e1e0d9; --axis:#c3c2b7; --series-1:#2a78d6;
  --deemph:#c3c2b7; --ring:#fcfcfb; --border:rgba(11,11,11,0.10);
  --ramp-0:#f0efec; --ramp-1:#cde2fb; --ramp-2:#86b6ef; --ramp-3:#3987e5; --ramp-4:#1c5cab; --ramp-5:#0d366b; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .viz-root {
  color-scheme: dark; --surface-1:#1a1a19; --page:#0d0d0d; --text-primary:#f0efec; --text-secondary:#c3c2b7;
  --muted:#898781; --grid:#2c2c2a; --axis:#383835; --series-1:#3987e5; --deemph:#52514e; --ring:#1a1a19;
  --border:rgba(255,255,255,0.10);
  --ramp-0:#242422; --ramp-1:#104281; --ramp-2:#1c5cab; --ramp-3:#3987e5; --ramp-4:#86b6ef; --ramp-5:#cde2fb; } }
:root[data-theme="dark"] .viz-root { color-scheme: dark; --surface-1:#1a1a19; --page:#0d0d0d;
  --text-primary:#f0efec; --text-secondary:#c3c2b7; --muted:#898781; --grid:#2c2c2a; --axis:#383835;
  --series-1:#3987e5; --deemph:#52514e; --ring:#1a1a19; --border:rgba(255,255,255,0.10);
  --ramp-0:#242422; --ramp-1:#104281; --ramp-2:#1c5cab; --ramp-3:#3987e5; --ramp-4:#86b6ef; --ramp-5:#cde2fb; }
body { margin:0; background:var(--page); }
.viz-root { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color:var(--text-primary);
  background:var(--page); padding:24px; max-width:1100px; margin:0 auto; }
h1 { font-size:22px; font-weight:600; margin:0 0 4px; } h2 { font-size:16px; font-weight:600; margin:32px 0 4px; }
p.sub, p.note { color:var(--text-secondary); font-size:13px; margin:2px 0 12px; line-height:1.45; max-width:860px; }
.card { background:var(--surface-1); border:1px solid var(--border); border-radius:8px; padding:16px; margin:8px 0; }
.tiles { display:flex; gap:12px; flex-wrap:wrap; }
.tile { background:var(--surface-1); border:1px solid var(--border); border-radius:8px; padding:12px 16px; min-width:140px; }
.tile .label { color:var(--text-secondary); font-size:12px; } .tile .value { font-size:22px; font-weight:600; margin-top:2px; }
svg text { font-family: inherit; } .axis text, .tick { fill:var(--muted); font-size:11px; }
.lbl { fill:var(--text-secondary); font-size:12px; } .lbl-strong { fill:var(--text-primary); font-size:12px; font-weight:600; }
.grid line { stroke:var(--grid); stroke-width:1; } .baseline { stroke:var(--axis); stroke-width:1; }
.ref { stroke:var(--muted); stroke-width:1; }
[data-tip]:hover, [data-tip]:focus { opacity:0.8; outline:none; }
.legend { display:flex; gap:16px; font-size:12px; color:var(--text-secondary); margin:4px 0 8px; align-items:center; }
.sw { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px; vertical-align:-1px; }
.multiples { display:grid; grid-template-columns:repeat(auto-fill, minmax(330px, 1fr)); gap:12px; }
.multiples .card { margin:0; } .panel-title { font-size:13px; font-weight:600; margin-bottom:4px; }
table { border-collapse:collapse; font-size:12px; width:100%; }
th, td { text-align:right; padding:6px 8px; border-bottom:1px solid var(--grid); font-variant-numeric:tabular-nums; }
th { color:var(--text-secondary); font-weight:600; } th:first-child, td:first-child { text-align:left; }
#tip { position:fixed; pointer-events:none; background:var(--surface-1); border:1px solid var(--border);
  border-radius:6px; padding:6px 8px; font-size:12px; color:var(--text-primary); box-shadow:0 2px 8px rgba(0,0,0,0.12);
  display:none; max-width:280px; white-space:pre-line; z-index:10; }
.toggle { float:right; font-size:12px; color:var(--text-secondary); background:none; border:1px solid var(--border);
  border-radius:6px; padding:4px 8px; cursor:pointer; }
"""

JS = """
const tip = document.getElementById('tip');
function show(e) { const t = e.currentTarget.getAttribute('data-tip'); if (!t) return;
  tip.textContent = t; tip.style.display = 'block'; move(e); }
function move(e) { const r = e.currentTarget.getBoundingClientRect();
  const x = (e.clientX !== undefined && e.clientX) ? e.clientX : r.right;
  const y = (e.clientY !== undefined && e.clientY) ? e.clientY : r.top;
  tip.style.left = Math.min(x + 14, window.innerWidth - 300) + 'px'; tip.style.top = (y + 14) + 'px'; }
function hide() { tip.style.display = 'none'; }
document.querySelectorAll('[data-tip]').forEach(el => { el.setAttribute('tabindex', '0');
  el.addEventListener('pointerenter', show); el.addEventListener('pointermove', move);
  el.addEventListener('pointerleave', hide); el.addEventListener('focus', show); el.addEventListener('blur', hide); });
const tb = document.getElementById('theme');
if (tb) tb.addEventListener('click', () => { const r = document.documentElement;
  const dark = r.getAttribute('data-theme') === 'dark' ||
    (!r.getAttribute('data-theme') && window.matchMedia('(prefers-color-scheme: dark)').matches);
  r.setAttribute('data-theme', dark ? 'light' : 'dark'); });
"""


def _e(s) -> str:
    return html.escape(str(s), quote=True)


def _fmt(x, d=2):
    if x is None:
        return "n/a"
    if isinstance(x, float) and (math.isinf(x) or math.isnan(x)):
        return "n/a"
    if abs(x) >= 10000:
        return f"{x / 1000:.1f}K"
    if abs(x) >= 100:
        return f"{x:,.0f}"
    return f"{x:.{d}f}"


def _ticks(lo, hi, n=5):
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=10 * mag)
    t = math.ceil(lo / step) * step
    out = []
    while t <= hi + 1e-9:
        out.append(round(t, 10))
        t += step
    return out


def _scatter(rows) -> str:
    """Efficiency (predicted samples/s) vs diversity, one point per strategy; the frontier in the
    series hue, dominated strategies in gray."""
    W, H, L, R, T, B = 1060, 420, 64, 210, 16, 44
    xs = [r["sps"] for r in rows]
    ys = [r["div"]["diversity"] for r in rows]
    xmax = max(xs) * 1.12
    ymax = max(1.15, max(ys) * 1.08)
    X = lambda v: L + (v / xmax) * (W - L - R)
    Y = lambda v: T + (1 - v / ymax) * (H - T - B)
    front = []
    for i, r in enumerate(rows):
        dominated = any((xs[j] >= xs[i] and ys[j] >= ys[i]) and (xs[j] > xs[i] or ys[j] > ys[i]) for j in range(len(rows)))
        front.append(not dominated)
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Predicted throughput against label diversity per strategy">']
    out.append('<g class="grid">')
    for t in _ticks(0, ymax):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>')
    out.append("</g>")
    for t in _ticks(0, xmax):
        out.append(f'<text class="tick" x="{X(t):.1f}" y="{H - B + 16}" text-anchor="middle">{_e(_fmt(t, 0))}</text>')
    for t in _ticks(0, ymax):
        out.append(f'<text class="tick" x="{L - 8}" y="{Y(t) + 4:.1f}" text-anchor="end">{t:.2g}</text>')
    out.append(f'<line class="baseline" x1="{L}" x2="{W - R}" y1="{H - B}" y2="{H - B}"/>')
    out.append(f'<line class="ref" x1="{L}" x2="{W - R}" y1="{Y(1):.1f}" y2="{Y(1):.1f}"/>')
    out.append(f'<text class="tick" x="{L + 6}" y="{Y(1) - 6:.1f}">true shuffle = 1.0</text>')
    out.append(f'<text class="tick" x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">predicted samples/s (storage model)</text>')
    out.append(f'<text class="tick" x="14" y="{(T + H - B) / 2}" transform="rotate(-90 14 {(T + H - B) / 2})" text-anchor="middle">diversity (distinct labels / i.i.d.)</text>')
    # Labels: place to the right; nudge to avoid overlaps.
    placed = []
    order = sorted(range(len(rows)), key=lambda i: Y(ys[i]))
    for i in order:
        x, y = X(xs[i]), Y(ys[i])
        ly = y + 4
        for px, py in placed:
            if abs(ly - py) < 15 and abs(x - px) < 230:
                ly = py + 15
        placed.append((x, ly))
        r = rows[i]
        tipt = (f"{r['name']}\n{_fmt(r['sps'], 0)} samples/s predicted ({r['binding']}-bound)\n"
                f"diversity {ys[i]:.3f}; largest class p95 {100 * r['div']['top_share_p95']:.1f}%\n"
                f"{_fmt(r['gets_k'], 1)} GETs per 1,000 samples")
        color = "var(--series-1)" if front[i] else "var(--deemph)"
        out.append(f'<g data-tip="{_e(tipt)}"><circle cx="{x:.1f}" cy="{y:.1f}" r="14" fill="transparent"/>'
                   f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" stroke="var(--ring)" stroke-width="2"/></g>')
        out.append(f'<text class="{"lbl-strong" if front[i] else "lbl"}" x="{x + 10:.1f}" y="{ly:.1f}">{_e(r["name"])}</text>')
    out.append("</svg>")
    legend = ('<div class="legend"><span><span class="sw" style="background:var(--series-1)"></span>on the frontier '
              '(nothing is both faster and more diverse)</span><span><span class="sw" style="background:var(--deemph)">'
              '</span>dominated</span></div>')
    return legend + "".join(out)


def _bars(rows, key, fmt, unit, title) -> str:
    """Ranked horizontal bars, one hue; value at the tip."""
    rs = sorted(rows, key=lambda r: -r[key])
    W, L, R, bh, gap = 1060, 210, 110, 16, 12
    H = len(rs) * (bh + gap) + 8
    vmax = max(r[key] for r in rs) or 1
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{_e(title)}">']
    for i, r in enumerate(rs):
        y = 4 + i * (bh + gap)
        w = max(2.0, (r[key] / vmax) * (W - L - R))
        x0 = L
        # 4px rounded data end, square at the baseline.
        rr = min(4, w / 2)
        path = (f"M{x0},{y} H{x0 + w - rr} Q{x0 + w},{y} {x0 + w},{y + rr} V{y + bh - rr} "
                f"Q{x0 + w},{y + bh} {x0 + w - rr},{y + bh} H{x0} Z")
        out.append(f'<text class="lbl" x="{L - 10}" y="{y + bh - 4}" text-anchor="end">{_e(r["name"])}</text>')
        out.append(f'<path d="{path}" fill="var(--series-1)" data-tip="{_e(r["name"] + chr(10) + fmt(r[key]) + " " + unit)}"/>')
        out.append(f'<text class="lbl" x="{x0 + w + 8:.1f}" y="{y + bh - 4}">{_e(fmt(r[key]))}</text>')
    out.append(f'<line class="baseline" x1="{L}" x2="{L}" y1="0" y2="{H}"/></svg>')
    return "".join(out)


def _multiples(rows, epoch_steps) -> str:
    """Distinct labels per batch over the viewed steps, one panel per strategy, one y-scale."""
    W, H, L, R, T, B = 330, 130, 34, 8, 8, 22
    ymax = max(max(r["div"]["distinct_per_step"].max() for r in rows), max(r["div"]["distinct_iid"] for r in rows)) * 1.08
    cards = []
    for r in rows:
        d = r["div"]["distinct_per_step"]
        n = len(d)
        bins = min(n, 300)
        edges = np.linspace(0, n, bins + 1).astype(int)
        vals = np.array([d[edges[i]:edges[i + 1]].mean() for i in range(bins)])
        X = lambda i: L + i / max(bins - 1, 1) * (W - L - R)
        Y = lambda v: T + (1 - v / ymax) * (H - T - B)
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
        exp = r["div"]["distinct_iid"]
        parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="distinct labels per batch, {_e(r["name"])}">']
        parts.append('<g class="grid">')
        for t in _ticks(0, ymax, 3):
            parts.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>')
            parts.append(f'<text class="tick" x="{L - 6}" y="{Y(t) + 4:.1f}" text-anchor="end">{t:.0f}</text>')
        parts.append("</g>")
        for e in range(1, len(epoch_steps)):
            xe = L + (sum(epoch_steps[:e]) / n) * (W - L - R)
            if xe < W - R:
                parts.append(f'<line class="baseline" x1="{xe:.1f}" x2="{xe:.1f}" y1="{T}" y2="{H - B}"/>')
                parts.append(f'<text class="tick" x="{xe + 3:.1f}" y="{T + 10}">epoch {e + 1}</text>')
        parts.append(f'<line class="ref" x1="{L}" x2="{W - R}" y1="{Y(exp):.1f}" y2="{Y(exp):.1f}"/>')
        parts.append(f'<polyline points="{pts}" fill="none" stroke="var(--series-1)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        tipt = (f"{r['name']}\nmean {r['div']['distinct_mean']:.1f} distinct labels per batch of {r['div']['batch']}\n"
                f"i.i.d. expectation {exp:.1f} (gray line)")
        parts.append(f'<rect x="{L}" y="{T}" width="{W - L - R}" height="{H - T - B}" fill="transparent" data-tip="{_e(tipt)}"/>')
        parts.append(f'<text class="tick" x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">step</text></svg>')
        cards.append(f'<div class="card"><div class="panel-title">{_e(r["name"])}</div>{"".join(parts)}</div>')
    return f'<div class="multiples">{"".join(cards)}</div>'


def _heatmaps(rows, names, label_bins=40, step_bins=120) -> str:
    """Label bins (rows, in label-id order) x step bins: how many samples of each label range each
    stretch of training sees. A true shuffle is an even wash; clustered strategies show blocks."""
    sel = [r for r in rows if r["name"] in names]
    if not sel:
        return ""
    cards = []
    for r in sel:
        steps = np.asarray(r["view"].samples["step"])
        labels = np.asarray(r["view"].samples["label"])
        s0, s1 = steps.min(), steps.max() + 1
        lmin, lmax = labels.min(), labels.max() + 1
        sb = ((steps - s0) * step_bins // max(s1 - s0, 1)).clip(0, step_bins - 1)
        lb = ((labels - lmin) * label_bins // max(lmax - lmin, 1)).clip(0, label_bins - 1)
        grid = np.zeros((label_bins, step_bins))
        np.add.at(grid, (lb, sb), 1)
        exp = grid.mean()
        W, H, L, T, B = 330, 170, 34, 6, 22
        cw, ch = (W - L - 4) / step_bins, (H - T - B) / label_bins
        ramp = ["var(--ramp-0)", "var(--ramp-1)", "var(--ramp-2)", "var(--ramp-3)", "var(--ramp-4)", "var(--ramp-5)"]
        # Ratio to the even wash, bucketed: <0.5, <0.8, <1.25, <2, <4, >=4.
        cuts = [0.5, 0.8, 1.25, 2.0, 4.0]
        parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="label x step heatmap, {_e(r["name"])}">']
        for i in range(label_bins):
            for j in range(step_bins):
                v = grid[i, j] / exp if exp else 0
                k = sum(v >= c for c in cuts)
                parts.append(f'<rect x="{L + j * cw:.2f}" y="{T + i * ch:.2f}" width="{cw + 0.05:.2f}" height="{ch + 0.05:.2f}" fill="{ramp[k]}"/>')
        parts.append(f'<rect x="{L}" y="{T}" width="{W - L - 4}" height="{H - T - B}" fill="transparent" data-tip="{_e(r["name"] + chr(10) + "rows: label ranges (id order); columns: stretches of steps" + chr(10) + "darker = more samples of that label range than an even spread")}"/>')
        parts.append(f'<text class="tick" x="{L - 6}" y="{T + 8}" text-anchor="end">{lmin}</text>')
        parts.append(f'<text class="tick" x="{L - 6}" y="{H - B}" text-anchor="end">{lmax - 1}</text>')
        parts.append(f'<text class="tick" x="{(L + W) / 2}" y="{H - 6}" text-anchor="middle">step {s0}-{s1 - 1}</text></svg>')
        cards.append(f'<div class="card"><div class="panel-title">{_e(r["name"])}</div>{"".join(parts)}</div>')
    leg = ('<div class="legend">samples vs an even spread:' + "".join(
        f'<span><span class="sw" style="border-radius:2px;background:var(--ramp-{k})"></span>{t}</span>'
        for k, t in enumerate(["< 0.5x", "0.5-0.8x", "0.8-1.25x", "1.25-2x", "2-4x", ">= 4x"])) + "</div>")
    return leg + f'<div class="multiples">{"".join(cards)}</div>'


def _table(rows, base) -> str:
    head = ["strategy", "predicted samples/s", "bound by", "GETs / 1,000 samples", "MB / GET", "diversity",
            "largest class p95", "pair recurrence (x global)", "well-formed", "coverage"]
    out = ["<table><thead><tr>" + "".join(f"<th>{_e(h)}</th>" for h in head) + "</tr></thead><tbody>"]
    for r in rows:
        d = r["div"]
        rec = d["pair_recurrence"] / base if d["pair_recurrence"] and base else None
        cells = [r["name"], _fmt(r["sps"], 0), r["binding"], _fmt(r["gets_k"], 1), _fmt(r["mb_get"], 2),
                 f"{d['diversity']:.3f}", f"{100 * d['top_share_p95']:.1f}%", _fmt(rec, 1) + ("x" if rec else ""),
                 f"{100 * r['well_formed']:.1f}%", _fmt(d["coverage"], 3)]
        out.append("<tr>" + "".join(f"<td>{_e(c)}</td>" for c in cells) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def _apply(pipe, overrides):
    from forebay import Window

    ov = dict(overrides)
    if "window_reuse" in ov:
        ov["window"] = Window(reuse=ov.pop("window_reuse"))
    if isinstance(ov.get("window"), dict):
        ov["window"] = Window(**ov["window"])
    return replace(pipe, plan=replace(pipe.plan, **ov))


def compare(pipe, strategies: dict | None = None, *, epochs: int = 3, out: str = "plan_report.html",
            storage: dict | None = None, decode_ms_per_sample: float | None = None, decode_threads: int = 1,
            heatmaps: tuple | None = None, title: str | None = None, theme_toggle: bool = True) -> dict:
    """Write an HTML report comparing `strategies` (name -> Plan overrides, e.g. {"shuffle": "runs:64"}
    or {"window_reuse": 4, "rule": "distinct"}) for an image pipeline over `epochs` epochs. `storage`:
    PlanView.estimate's latency_ms / bandwidth_gbps / concurrency (defaults by source). Returns the
    metrics per strategy."""
    strategies = strategies or DEFAULT_STRATEGIES
    storage = storage or {}
    first = pipe.plan_view(steps=1)
    n = first.epoch_samples
    batch = pipe.plan.local_batch
    spe = -(-n // batch)
    steps = epochs * spe
    rows = []
    for name, ov in strategies.items():
        p = _apply(pipe, ov)
        v = p.plan_view(steps=steps)
        d = diversity(v)
        s = v.summary()
        e = v.estimate(decode_ms_per_sample=decode_ms_per_sample, decode_threads=decode_threads, **storage)
        wf = np.asarray(v.steps.get("well_formed", np.ones(len(v.steps["step"]), bool)), bool).mean()
        rows.append({"name": name, "view": v, "div": d, "sps": e["samples_per_s"], "binding": e["binding"],
                     "gets_k": 1000 * s["gets_per_sample"], "mb_get": s["mb_per_get"], "well_formed": float(wf),
                     "model": e["model"]})
    base = next((r["div"]["pair_recurrence"] for r in rows if not strategies[r["name"]]), None) or \
        rows[0]["div"]["pair_recurrence"]
    for r in rows:
        r["recur_x"] = (r["div"]["pair_recurrence"] / base) if base else 0.0
    labels = np.asarray(rows[0]["view"].samples["label"]) if "label" in rows[0]["view"].samples else None
    same = None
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
        least = min(rows[1:], key=lambda r: r["div"]["diversity"])["name"] if len(rows) > 1 else None
        heat = tuple(dict.fromkeys([rows[0]["name"], least] + [r["name"] for r in rows if r["name"].startswith("window")][:4]))
        heat = tuple(h for h in heat if h)
    epoch_steps = [spe] * epochs
    model = rows[0]["model"]
    src = pipe.plan.source.uri
    best = max(rows, key=lambda r: r["sps"] if r["div"]["diversity"] >= 0.95 else -1)
    title = title or f"Sampling strategies for {src.rstrip('/').split('/')[-1]}"
    tiles = [("rows", f"{n:,}"), ("labels", f"{len(np.unique(labels)) if labels is not None else 'n/a'}"),
             ("batch", f"{batch}"), ("epochs viewed", f"{epochs} ({steps:,} steps)"),
             ("fastest at >= 0.95 diversity", f"{best['name']}")]
    order_note = ""
    if same:
        order_note = (f"Storage order: {same[0]:.1f}% of neighbouring rows share a label (random order: {same[1]:.1f}%)"
                      + (" - the rows are sorted by label, so strategies that read runs of adjacent rows batch "
                         "near-duplicates." if same[0] > max(5 * same[1], same[1] + 10) else
                         " - the rows are stored in random order, so runs of adjacent rows still mix labels; their "
                         "cost shows up as pattern reuse across epochs (pair recurrence)."))
    model_note = (f"Storage model: {model['latency_ms']:g} ms per request, {model['bandwidth_gbps']:g} GB/s, "
                  f"{model['concurrency']} concurrent requests" +
                  (f"; decode {model['decode_ms_per_sample']} ms per sample on {model['decode_threads']} threads"
                   if model.get("decode_ms_per_sample") else "; decode not modelled") +
                  ". The loader is pipelined, so the slowest stage's total binds. Predictions, not measurements: "
                  "check one with a short run and pipe.explain().")
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_e(title)}</title><style>{CSS}</style></head><body><div class="viz-root">
{'<button class="toggle" id="theme" type="button">Light / dark</button>' if theme_toggle else ''}
<h1>{_e(title)}</h1>
<p class="sub">{_e(src)} &middot; computed from forebay's deterministic plan (no data read): these are the batches training will see.</p>
<div class="tiles">{"".join(f'<div class="tile"><div class="label">{_e(a)}</div><div class="value">{_e(b)}</div></div>' for a, b in tiles)}</div>
<p class="note">{_e(order_note)}</p>
<h2>Throughput against diversity</h2>
<p class="sub">Each point is one strategy. Right is faster to read; up is more distinct labels per batch than a true shuffle would give (1.0). Hover a point for its numbers.</p>
<div class="card">{_scatter(rows)}</div>
<p class="note">{_e(model_note)}</p>
<h2>Requests per 1,000 samples</h2>
<p class="sub">Each GET pays a round trip on object storage: fewer, larger reads are what make remote training fast.</p>
<div class="card">{_bars(rows, "gets_k", lambda v: _fmt(v, 1), "GETs per 1,000 samples", "GETs per 1,000 samples")}</div>
<h2>Pattern reuse across epochs</h2>
<p class="sub">Of the row pairs that share a batch in one epoch, how many share one again in the next, relative to the global shuffle. Cheap strategies reuse their patterns; whether that matters depends on the model (usually little).</p>
<div class="card">{_bars(rows, "recur_x", lambda v: _fmt(v, 1) + "x", "times the global shuffle's pair recurrence", "pair recurrence")}</div>
<h2>Distinct labels per batch over training</h2>
<p class="sub">One panel per strategy, same scale; the gray line is the expectation for i.i.d. draws. Hairlines mark epoch boundaries.</p>
{_multiples(rows, epoch_steps)}
<h2>Where each label range lands in training</h2>
<p class="sub">Label ranges (rows) against stretches of steps (columns). A true shuffle is an even wash; strategies that read clustered storage show blocks of a few labels at a time.</p>
{_heatmaps(rows, heat)}
<h2>All metrics</h2>
<div class="card">{_table(rows, base)}</div>
<p class="note">Diversity: mean distinct labels per batch / the i.i.d. expectation from the label frequencies. Largest class p95: the 95th percentile over batches of the most frequent label's share. Pair recurrence: sampled over 4,000 rows. Coverage: share of rows used at least once per complete epoch. Well-formed: share of batches satisfying the batch rule.</p>
<div id="tip" role="tooltip"></div></div><script>{JS}</script></body></html>"""
    with open(out, "w") as f:
        f.write(doc)
    summary = {r["name"]: {k: (v if not isinstance(v, np.ndarray) else None) for k, v in r["div"].items()
                           if k not in ("distinct_per_step", "step")} | {"samples_per_s": r["sps"], "binding": r["binding"],
                                                                        "gets_per_1000": r["gets_k"], "mb_per_get": r["mb_get"],
                                                                        "well_formed": r["well_formed"]} for r in rows}
    return summary


def main(argv=None):
    import forebay as fb

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("uri")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--out", default="plan_report.html")
    ap.add_argument("--endpoint", default=None)
    ap.add_argument("--latency-ms", type=float, default=None)
    ap.add_argument("--bandwidth-gbps", type=float, default=None)
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument("--decode-ms", type=float, default=None)
    ap.add_argument("--decode-threads", type=int, default=1)
    a = ap.parse_args(argv)
    pipe = fb.Pipeline(fb.Plan(fb.Dataset(a.uri, endpoint=a.endpoint), batch=a.batch)).image(size=224)
    storage = {k: v for k, v in (("latency_ms", a.latency_ms), ("bandwidth_gbps", a.bandwidth_gbps),
                                 ("concurrency", a.concurrency)) if v is not None}
    res = compare(pipe, epochs=a.epochs, out=a.out, storage=storage, decode_ms_per_sample=a.decode_ms,
                  decode_threads=a.decode_threads)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if not isinstance(vv, float) or math.isfinite(vv)}
                      for k, v in res.items()}, indent=1, default=str)[:2000])
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
