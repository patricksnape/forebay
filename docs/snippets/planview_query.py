import forebay

pipe = (
    forebay.Pipeline(
        forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=32, seed=0)
    )
    .image()
    .transform(forebay.RandomResizedCrop(224), forebay.HFlip())
)

# what the first 16 steps read, with no IO and no GPU
view = pipe.plan_view(steps=16)
print(view)
print(
    view.sql(
        "SELECT label, COUNT(*) AS n FROM samples GROUP BY label ORDER BY label"
    )
)

summary = view.summary()
print(
    {
        k: round(v, 3) if isinstance(v, float) else v
        for k, v in summary.items()
        if k != "bytes_per_sample"
    }
)

est = view.estimate(
    latency_ms=60, concurrency=32, decode_ms_per_sample=0.4, decode_threads=10
)
print(
    est["binding"],
    round(est["samples_per_s"]),
    {k: f"{v:.0f}" for k, v in est["stage_samples_per_s"].items()},
)

# Compare another plan for the same pipeline without changing the pipeline.
print(
    pipe.plan_view(steps=16, shuffle=forebay.Runs(8)).summary()[
        "gets_per_sample"
    ]
)

view.save("data/plan", estimate=est)
