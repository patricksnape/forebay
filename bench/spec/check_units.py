"""Units from annotations on a video dataset (e.g. K400 val): fb.Clips(within=set) and
fb.Clips(within=set, tile=fb.Tile(...)) build unit tables with per-unit attributes; where / weights / rules / fields run over units; the lane
delivers exactly Plan.view's clips (classic and window plans, and resumed).
python bench/spec/check_units.py URI   (writes and removes annotation set "check_events")"""
import os
import shutil
import sys
import tempfile

import numpy as np
import forebay as fb

uri = sys.argv[1]
ds = fb.Dataset(uri)
SET = "check_events"
setdir = os.path.join(uri, "_forebay", "annotations", SET)
shutil.rmtree(setdir, ignore_errors=True)
fb.annotations._CACHE.clear()

# 1. Synthetic events: 1-3 per video, each with an action category and a confidence.
key, keys = fb.annotations.row_keys(ds)
dur = np.asarray(fb.attributes(ds)["duration_s"], float)
rng = np.random.default_rng(0)
tmp = tempfile.mkdtemp()
csv = os.path.join(tmp, "events.csv")
n_ev = 0
with open(csv, "w") as f:
    f.write("key,start,end,action,conf\n")
    for k, d in zip(keys, dur):
        for _ in range(rng.integers(1, 4)):
            a = rng.uniform(0, max(d - 2, 0.1))
            b = min(d, a + rng.uniform(1.0, 6.0))
            f.write(f"{k},{a:.3f},{b:.3f},{rng.choice(['run', 'jump', 'sit', 'wave'], p=[.55, .25, .15, .05])},"
                    f"{rng.random():.3f}\n")
            n_ev += 1
ann = fb.annotations.annotate(ds, SET)
ann.from_table(csv, on="key", start="start", end="end", columns={"action": fb.annotations.Category(), "conf": fb.annotations.Numeric()})
ann.commit()
fb.annotations._CACHE.clear()
attrs = fb.attributes(ds)
assert SET in attrs.intervals and len(attrs.intervals[SET]["row"]) == n_ev


def pipe(within=None, tile=None, *sources, **plan):
    units = fb.Clips(frames=8, stride=4, within=within, tile=tile)
    return (fb.Pipeline(fb.Plan(ds, global_batch_size=8, units=units, **plan), fb.Video(), *sources).transform(fb.Resize((160, 160)))
            .to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(lookahead=4))))


def lane_matches(p, view, steps=12, start=0):
    it = p.steps(start_step=start) if start else p
    units, rows, fields = [], [], []
    for i, (_, b) in enumerate(it):
        units += list(b["unit"])
        rows += b["row"].tolist()
        if "action" in b:
            fields += b["action"].cpu().tolist()
        if i == steps - 1:
            break
    lo = start * 8
    assert units == view.samples["unit"][lo:lo + 8 * steps].tolist(), "units differ from Plan.view"
    assert rows == view.samples["row"][lo:lo + 8 * steps].tolist(), "rows differ from Plan.view"
    return fields


# 2. Clips within the set: one unit per event; unit attributes = row attributes + event columns + seconds.
p = pipe(SET)
ua = p._unit_attributes()
assert ua.rows == n_ev and {"action", "conf", "seconds", "row", "duration_s"} <= set(ua.keys())
v = p.plan.view(steps=12, columns=("action", "seconds"))
sm = v.samples
assert np.allclose(sm["seconds"], ua.end[sm["unit"]] - ua.start[sm["unit"]])
lane_matches(p, v)
print(f"Clips(within={SET!r}): {n_ev} units; 96 clips match Plan.view")

# 3. where + Balance over interval columns, Distinct over videos, fields per unit; classic + window.
spec = dict(where="conf > 0.3 and seconds >= 2", weights=fb.Balance("action"), rule=fb.Distinct("row"))
for name, extra in (("default window", {}), ("window reuse 2", {"window": fb.StorageWindow(reuse=2, pool_mb=128, block_mb=16)})):
    p = pipe(SET, None, fb.Fields("action"), **spec, **extra)
    v = p.plan.view(steps=60, columns=("action", "conf", "seconds", "row"))
    sm = v.samples
    assert (sm["conf"] > 0.3).all() and (sm["seconds"] >= 2).all(), "where violated"
    share = np.bincount(sm["action"], minlength=4) / len(sm["action"])
    raw = np.bincount(ua["action"], minlength=4) / ua.rows
    ok = np.mean([len(set(g)) == len(g) for g in sm["row"].reshape(-1, 8)])
    f = lane_matches(p, v)
    assert f == sm["action"][:len(f)].tolist(), "fields differ"
    resumed = pipe(SET, None, **spec, **extra)
    lane_matches(resumed, v, steps=4, start=20)
    print(f"{name}: action share raw {np.round(raw, 2)} -> balanced {np.round(share, 2)}; "
          f"one clip per video in {ok:.1%} of batches; lane, fields and resume match")

# 4. Windows within events (2 s, stride 1 s) and over whole videos.
p = pipe(SET, fb.Tile(2.0, stride=1.0), where="action == 'run'")
ua = p._unit_attributes()
assert (ua.end - ua.start <= 2.0 + 1e-9).all()
v = p.plan.view(steps=12, columns=("action",))
assert (v.samples["action"] == ua.names["action"].index("run")).all()
lane_matches(p, v)
pw = pipe(None, fb.Tile(4.0))
uw = pw._unit_attributes()
vw = pw.plan.view(steps=10)
assert uw.rows == vw.epoch_samples, (uw.rows, vw.epoch_samples)
print(f"Windows: {ua.rows} 2 s windows in events; whole-video Tile(4.0): {uw.rows} units")

shutil.rmtree(setdir)
print("ok")
