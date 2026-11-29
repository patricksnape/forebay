import itertools

import torch

import forebay

ds = forebay.Dataset("data/mixed_ds")
mv = forebay.UnitTable.multiview(ds, clips=1, crops=3, frames=8, stride=2, short=64)   # 3 crops of one clip
plan = forebay.Plan(ds, batch=3, shuffle=forebay.Shuffle.NONE, units=mv)
pipe = forebay.Pipeline(plan).video(frames=8, stride=2, size=64, crop=forebay.VideoCrop.UNITS)


def run(p):
    return [b["video"].clone() for _, b in itertools.islice(p.to_torch("cuda:0"), 4)]


pooled = pipe.tuned(forebay.Tuning(video=forebay.tuning.Video(gpu_pool_mb=64)))
for name, p in (("no pool", pipe), ("gpu_pool_mb=64", pooled)):
    s = p.plan_view(resolve=True, steps=6).summary()      # the pool's hits are modelled in the plan view
    print(f"{name:15} frames decoded per shown {s['decoded_per_shown']:.2f}, GETs per clip {s['gets_per_sample']:.2f}")
print("same pixels:", all(torch.equal(a, b) for a, b in zip(run(pipe), run(pooled))))
