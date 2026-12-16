import itertools

import torch

import forebay

ds = forebay.Dataset("data/mixed_ds")
# 3 crops of one clip per video.
mv = forebay.UnitTable.multiview(
    ds, clips=1, crops=3, frames=8, stride=2, short=64
)
plan = forebay.Plan(
    ds, global_batch_size=3, shuffle=forebay.Shuffle.NONE, units=mv
)
pipe = (
    forebay.Pipeline(plan)
    .video(frames=8, stride=2, crop=forebay.VideoCrop.UNITS)
    .transform(forebay.Resize((64, 64)))
)


def run(p: forebay.Pipeline) -> list[torch.Tensor]:
    """Copies of the first 4 batches of `p`."""
    return [
        b["video"].clone() for _, b in itertools.islice(p.to_torch("cuda:0"), 4)
    ]


pooled = pipe.tuned(forebay.Tuning(video=forebay.tuning.Video(gpu_pool_mb=64)))
for name, p in (("no pool", pipe), ("gpu_pool_mb=64", pooled)):
    # The plan view models the pool's hits.
    s = p.plan_view(resolve=True, steps=6).summary()
    print(
        f"{name:15} frames decoded per shown {s['decoded_per_shown']:.2f}, GETs per clip {s['gets_per_sample']:.2f}"
    )
same_pixels = all(torch.equal(a, b) for a, b in zip(run(pipe), run(pooled)))
assert same_pixels
print("same pixels:", same_pixels)
