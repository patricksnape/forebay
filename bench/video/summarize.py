"""Table of a loadbench JSONL (mean of repeats per tag) + explain() findings of forebay runs.

    python summarize.py RESULTS.jsonl [--findings]
"""
import json
import sys
from collections import defaultdict

recs = [json.loads(l) for l in open(sys.argv[1])]
by = defaultdict(list)
for r in recs:
    by[r["tag"]].append(r)
print("| run | clips/s | frames/s | CPU cores | CPU ms/clip | PSS GB | NVDEC % | wait p50 ms | first batch s | n |")
print("|---|---|---|---|---|---|---|---|---|---|")
for tag, rs in by.items():
    m = lambda k: sum((r.get(k) or 0) for r in rs) / len(rs)
    rng = lambda k: f"{min(r[k] for r in rs):.1f}-{max(r[k] for r in rs):.1f}" if len(rs) > 1 else f"{rs[0][k]:.1f}"
    shp = rs[0].get("batch_shape") or []
    t = shp[1] if len(shp) == 5 else 1
    fps = f"{min(r['samples_per_s'] for r in rs) * t:.0f}-{max(r['samples_per_s'] for r in rs) * t:.0f}" if t > 1 else "-"
    print(f"| {tag} | {rng('samples_per_s')} | {fps} | {m('cpu_cores'):.1f} | {m('cpu_ms_per_sample'):.0f} | "
          f"{m('pss_peak_gb'):.1f} | {m('dec_util_mean'):.0f} | {m('wait_ms_p50'):.0f} | {m('first_batch_s'):.1f} | {len(rs)} |")
if "--findings" in sys.argv:
    for tag, rs in by.items():
        ex = rs[-1].get("explain")
        if not ex:
            continue
        print(f"\n### {tag}")
        for s in ex["summary"]:
            print(f"    {s}")
        for i, f in enumerate(ex["findings"][:4], 1):
            g = f" (est. {f['gain']:.1f}x)" if f["kind"] == "speed" and f["gain"] > 1.05 else ""
            print(f"  {i}. {f['title']}{g}")
