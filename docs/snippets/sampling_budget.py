import forebay

# data/asr holds 120 clips of 1 to 12 seconds. A batch holds at most 64 clips.
plan = forebay.Plan(forebay.Dataset("data/asr"), global_batch_size=64, seed=0)
edges = (3, 6, 9, 12)  # duration buckets; each batch holds clips of one bucket

fixed = forebay.Pipeline(plan).audio(rate=8000, buckets=edges)
budget = forebay.Pipeline(plan).audio(
    rate=8000,
    buckets=edges,
    budget=forebay.Budget(seconds=60, flush_epochs=True),
)

for name, pipe in (("batch of 64", fixed), ("Budget(60 s)", budget)):
    steps = pipe.plan_view(steps=12).steps
    print(f"{name:13} clips per step {steps['samples'].tolist()}")
    print(
        f"{'':13} clips x longest clip, seconds: {[round(float(n * t), 1) for n, t in zip(steps['samples'], steps['batch_seconds'])]}"
    )

v = budget.plan_view(steps=40)
print(
    "steps that hold epoch 0:",
    len(
        {
            int(s)
            for s, e in zip(v.samples["step"], v.samples["epoch"])
            if e == 0
        }
    ),
    "; steps_per_epoch(0):",
    budget.steps_per_epoch(0),
)

for step, batch in budget.to_torch("cuda:0"):
    print(
        step, tuple(batch["audio"].shape), "lengths", batch["length"].tolist()
    )
    if step == 2:
        break
