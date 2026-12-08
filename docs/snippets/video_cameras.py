import itertools

import forebay

ds = forebay.Dataset("data/cams")  # columns front and side: the same 4 episodes from two cameras
pipe = (
    forebay.Pipeline(forebay.Plan(ds, batch=2, seed=0))
    .video(frames=4, size=32, column="front")
    .video(frames=4, size=48, column="side")
    .to_torch("cuda:0")
)
for step, b in itertools.islice(pipe, 1):
    print({k: tuple(v.shape) for k, v in b.items() if hasattr(v, "shape")})
    print("rows", b["row"].tolist(), "start", b["start"].round(2).tolist())
