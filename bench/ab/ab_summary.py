"""Median old vs new per benchmark of an A/B output dir: python3 ab_summary.py DIR."""
import glob, json, statistics as st, sys
d = sys.argv[1]
res = {}
for f in sorted(glob.glob(f"{d}/*_*.json")):
    name = f.rsplit("/", 1)[1]
    if name.startswith("warm"):
        continue
    env = "old" if name.startswith("old") else "new"
    for k, v in json.load(open(f)).items():
        if isinstance(v, (int, float)):
            res.setdefault(k, {}).setdefault(env, []).append(v)
for k, r in res.items():
    o, n = st.median(r.get("old", [0])), st.median(r.get("new", [0]))
    print(f"{k:14s} old {o:9.1f}  new {n:9.1f}  {100 * (n / o - 1):+5.1f}%  (n={len(r.get('new', []))})")
    for e in ("old", "new"):
        print(f"{'':14s} {e} " + " ".join(f"{x:.0f}" for x in r.get(e, [])))
