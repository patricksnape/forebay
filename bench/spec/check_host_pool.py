"""Host decoded pools (Tuning(decoded_pool_mb)): audio (a row's decoded samples) and patches (a
volume's decompressed chunks, CPU decompression). Batches with the pool == without, bit for bit;
Plan.view models the hits (pool_hit / pool_hits) and the lane's counter lands within the planned
count over the consumed steps .. plus its read-ahead; estimate() charges only the misses' decode.
python bench/spec/check_host_pool.py LIBRISPEECH_LANCE VOLUME_LANCE"""
import sys

import numpy as np
import torch
import forebay as fb

audio_uri, vol_uri = sys.argv[1:3]
N = 30


def run(make, pool_mb, steps):
    t = fb.Tuning(pools=fb.tuning.Pools(decoded_pool_mb=pool_mb)) if pool_mb else None
    p = make().to_torch("cuda:0", tuning=t)
    it, out = iter(p), []
    for i, (_, b) in enumerate(it):
        out.append({k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()})
        if i == steps - 1:
            break
    it.close()
    hits = sum(lane.counters().get("pool_hits", 0) for lane in p._state["stats"]["lanes"])
    return hits, out


def same(a, b, keys):
    for x, y in zip(a, b):
        for k in keys:
            assert torch.equal(x[k], y[k]), f"{k} differs with the pool"


def hits_in_range(view, counted, steps, ahead):
    cum = np.cumsum(view.steps["pool_hits"])
    lo, hi = cum[steps - 1], cum[min(steps + ahead, len(cum)) - 1]
    assert lo <= counted <= hi, f"lane counted {counted} hits, plan {lo}..{hi}"
    return lo, hi


# Audio: 2 s random windows, each row oversampled 4x (weights) and served 4 times per read (window
# plan): the pool turns the repeat decodes into hits.
W = tuple([4.0] * len(fb.Pipeline(fb.Plan(fb.Dataset(audio_uri), global_batch_size=16), fb.Audio()).attributes()["duration"]))


def audio():
    return fb.Pipeline(fb.Plan(fb.Dataset(audio_uri), global_batch_size=16, seed=3, window=fb.StorageWindow(reuse=4),
                               weights=W, units=fb.Spans(seconds=2.0)), fb.Audio(rate=16000))


NA = 150  # repeats of a row land ~1,000 uses apart
_, a0 = run(audio, 0, NA)
ha, a1 = run(audio, 2048, NA)
same(a0, a1, ("audio", "length"))
assert all(list(x["row"]) == list(y["row"]) for x, y in zip(a0, a1))
v = audio().to_torch("cuda:0", tuning=fb.Tuning(pools=fb.tuning.Pools(decoded_pool_mb=2048))).view(steps=NA + 40)
v0 = audio().view(steps=NA + 40)
share = v.steps["pool_hits"][:NA].sum() / v.steps["samples"][:NA].sum()
print(f"audio: pooled == unpooled on {NA} batches; planned hits {share:.0%} of clips")
assert share > 0.25
e1 = v.estimate(decode_ms_per_audio_second=0.27, step_ms=0.0)
e0 = v0.estimate(decode_ms_per_audio_second=0.27, step_ms=0.0)
print(f"  estimate decode: {e0['decode_ms'].sum():.0f} -> {e1['decode_ms'].sum():.0f} ms")
assert e1["decode_ms"].sum() < 0.8 * e0["decode_ms"].sum()
print("  lane hits:", ha, "plan", hits_in_range(v, ha, NA, 40))


# Patches: 4 patches per volume per epoch, window reuse 4 (a volume read once), CPU decompression.
def patches():
    return fb.Pipeline(fb.Plan(fb.Dataset(vol_uri), global_batch_size=2, seed=5, window=fb.StorageWindow(reuse=4),
                               units=fb.Boxes(size=(96, 96, 96), per_row=4, centre=fb.Foreground("label", 0.5))),
                       fb.Tensor("image", role=fb.Role.IMAGE, decompress=fb.Decompress.CPU),
                       fb.Tensor("label", role=fb.Role.MASK, belongs_to="image"))


_, p0 = run(patches, 0, N)
hp, p1 = run(patches, 2048, N)
same(p0, p1, ("image", "label"))
vp = patches().to_torch("cuda:0", tuning=fb.Tuning(pools=fb.tuning.Pools(decoded_pool_mb=2048))).view(steps=N + 40)
share = vp.steps["pool_hits"][:N].sum() / vp.steps["chunks"][:N].sum()
print(f"patches: pooled == unpooled on {N} batches; planned hits {share:.0%} of chunks")
assert share > 0.2
ep = vp.estimate(decode_ms_per_sample=10, step_ms=0.0)
print(f"  estimate decode: {N * 2 * 10} ms unpooled -> {ep['decode_ms'][:N].sum():.0f} ms")
print("  lane hits:", hp, "plan", hits_in_range(vp, hp, N, 40))

# tradeoffs(): a candidate's tuning changes only the modelled decode (pool hits), not the reads.
t = audio().tradeoffs([{"window": fb.StorageWindow(reuse=4)},
                       {"window": fb.StorageWindow(reuse=4), "tuning": fb.Tuning(pools=fb.tuning.Pools(decoded_pool_mb=2048))}],
                      steps=NA, print_report=False, decode_ms_per_audio_second=0.27, step_ms=0.0)
print(t.text())
assert t[0]["pool_hits"] is None and t[1]["pool_hits"] > 0.25
assert t[1]["samples_per_s"] > t[0]["samples_per_s"] and t[0]["gets_per_sample"] == t[1]["gets_per_sample"]
print("tradeoffs: pool candidate modelled")
print("ok")
