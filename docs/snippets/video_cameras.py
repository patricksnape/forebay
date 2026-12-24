import itertools

import forebay

# columns front and side: the same 4 episodes from two cameras
ds = forebay.Dataset("data/cams")
pipe = (
    forebay.Pipeline(
        forebay.Plan(
            ds,
            global_batch_size=2,
            seed=0,
            units=forebay.Clips(frames=4, column="front"),
        ),
        forebay.Video("front", name="front"),
        forebay.Video("side", name="side"),
    )
    .transform(forebay.Resize((32, 32)), columns=["front"])
    .transform(forebay.Resize((48, 48)), columns=["side"])
    .to_torch("cuda:0")
)
for step, b in itertools.islice(pipe.steps(), 1):
    print({k: tuple(v.shape) for k, v in b.items() if hasattr(v, "shape")})
    print("rows", b["row"].tolist(), "start", b["start"].round(2).tolist())
