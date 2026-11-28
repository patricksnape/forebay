"""GOP choice for keyframe-aligned clips keeps start-point variety: choose_gop measures each
candidate's keyframes per second on the encoded sample (~1 / GOP); with align=fb.Align.KEYFRAME the
default constraint (>= 1 start per second) excludes longer GOPs; a looser min_starts_per_s allows
them; random-start pipelines are unconstrained. python bench/spec/check_gop_starts.py K400_LANCE"""
import shutil
import sys

import forebay as fb

uri = sys.argv[1]
assert shutil.which("forebay-manifest"), "forebay-manifest on PATH"


def pipe(align):
    return fb.Pipeline(fb.Plan(fb.Dataset(uri), batch=8, seed=0)).video(frames=16, stride=2, size=112, align=align)


rk = fb.choose_gop(pipe("keyframe"), fb.Video(sample=8, steps=40))
print(rk.text())
for r in rk.rows:
    if r["gop"] is not None:
        assert abs(r["starts_per_s"] * r["gop"] - 1) < 0.25, f"gop {r['gop']}: {r['starts_per_s']:.2f} keyframes/s"
assert rk.chosen <= 1.0, "keyframe-aligned default allowed fewer than 1 start / s"
allowed = [r for r in rk.rows if r["gop"] is not None and r["gop"] <= 1.0]
assert rk.chosen == min(allowed, key=lambda r: (round(r["cost_ms"], 3), -r["gop"]))["gop"], "not the cheapest allowed"
loose = fb.choose_gop(pipe("keyframe"), fb.Video(sample=8, steps=40, min_starts_per_s=0.2, budget=1.01))
print("min_starts_per_s 0.2, budget 1.01 ->", loose.chosen)
assert loose.chosen > 1.0, "looser constraint should allow a longer, smaller GOP"
rr = fb.choose_gop(pipe("random"), fb.Video(sample=8, steps=40, budget=1.01))
print("random starts, budget 1.01 ->", rr.chosen, "(unconstrained)")
assert rr.chosen > 1.0
print("ok")
