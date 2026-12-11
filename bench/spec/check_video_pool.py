"""Video GPU decoded pool (Tuning(gpu_pool_mb)): keyframe-aligned clips of oversampled videos
(weights 4, window reuse 4), squashed (plain kernel) and fit=fb.Fit.CONTAIN with a pad colour (crop
kernel). Batches with the pool == without, bit for
bit, with NVDEC, CPU and hybrid decode (a clip filled by either decoder serves hits identically);
plan_view(resolve=True) models the hits (pool_hit: no read, no decode) and the lane's counter lands
in plan(consumed)..plan(consumed + read-ahead); estimate() drops the hits' decode.
python bench/spec/check_video_pool.py K400_LANCE"""
import sys

import numpy as np
import torch
import forebay as fb

uri = sys.argv[1]
N, MB = 60, 1024
n = int(fb.Pipeline(fb.Plan(fb.Dataset(uri), global_batch_size=8)).video(frames=16).transform(fb.Resize((224, 224))).plan_view(steps=1).epoch_samples)


def pipe(decode, pool, fit=fb.Fit.SQUASH, audio=False):
    p = (fb.Pipeline(fb.Plan(fb.Dataset(uri), global_batch_size=8, seed=1, window=fb.StorageWindow(reuse=4), weights=(4.0,) * n))
         .video(frames=16, stride=2, align=fb.Align.KEYFRAME, decode=decode).transform(fb.Resize((112, 112), fit=fit, fill=(30, 60, 90) if fit == "contain" else None)))
    if audio:
        p = p.audio(rate=16000, seconds=1.0)
    return p.to_torch("cuda:0", tuning=fb.Tuning(video=fb.tuning.Video(gpu_pool_mb=pool)) if pool else None)


def run(decode, pool, fit=fb.Fit.SQUASH, audio=False):
    p = pipe(decode, pool, fit, audio)
    it, out = iter(p), []
    for i, (_, b) in enumerate(it):
        out.append({k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()})
        if i == N - 1:
            break
    it.close()
    hits = sum(lane.counters().get("pool_hits", 0) for lane in p._state["stats"]["lanes"])
    return out, hits


view = pipe("nvdec", MB).plan_view(steps=N + 60, resolve=True)
v0 = pipe("nvdec", 0).plan_view(steps=N + 60, resolve=True)
share = view.samples["pool_hit"][: N * 8].mean()
print(f"planned: {share:.0%} of the first {N} batches' clips are pool hits")
assert share > 0.15
e1, e0 = view.estimate(step_ms=0.0), v0.estimate(step_ms=0.0)
print(f"estimate decode: {e0['decode_ms'][:N].sum():.0f} -> {e1['decode_ms'][:N].sum():.0f} ms; "
      f"bytes {v0.steps['bytes'][:N].sum() / 1e6:.0f} -> {view.steps['bytes'][:N].sum() / 1e6:.0f} MB")
assert e1["decode_ms"][:N].sum() < (1 - 0.8 * share) * e0["decode_ms"][:N].sum()
cum = np.cumsum(view.steps["pool_hits"])
refs = {fit: run("nvdec", 0, fit)[0] for fit in ("squash", "contain")}
for decode, fit in (("nvdec", "squash"), ("cpu", "squash"), ("hybrid", "squash"), ("nvdec", "contain"),
                    ("cpu", "contain")):
    ref = refs[fit]
    out, hits = run(decode, MB, fit)
    for k, (x, y) in enumerate(zip(ref, out)):
        assert list(x["row"]) == list(y["row"]), f"{decode}: rows differ"
        assert torch.equal(x["video"], y["video"]), f"{decode} batch {k}: pooled frames differ"
    lo, hi = cum[N - 1], cum[min(N + 40, len(cum)) - 1]
    print(f"{decode}, {fit}: pooled == unpooled on {N} batches; lane hits {hits} (plan {lo}..{hi})")
    assert lo <= hits <= hi
# With audio: hits read only their audio range; video and audio both equal the unpooled run.
ra, _ = run("nvdec", 0, audio=True)
pa, hits = run("hybrid", MB, audio=True)
for x, y in zip(ra, pa):
    assert torch.equal(x["video"], y["video"]) and torch.equal(x["audio"], y["audio"]), "audio run differs"
assert hits > 0 and ra[0]["audio"].abs().sum() > 0
va = pipe("nvdec", MB, audio=True).plan_view(steps=N, resolve=True)
assert va.steps["pool_hits"].sum() == view.steps["pool_hits"][:N].sum()
print(f"with audio (hybrid): pooled == unpooled, video and audio, on {N} batches; lane hits {hits}")
print("ok")
