import forebay

# data/asr holds 120 clips of 1 to 12 seconds. A batch holds at most 64 clips.
ds = forebay.Dataset("data/asr")
edges = (3, 6, 9, 12)  # duration buckets; each batch holds clips of one bucket

fixed = forebay.Plan(
    ds,
    global_batch_size=64,
    seed=0,
    units=forebay.Spans(),
    batching=forebay.Buckets(seconds=edges),
)
budget = forebay.Plan(
    ds,
    global_batch_size=64,
    seed=0,
    units=forebay.Spans(),
    batching=forebay.Budget(seconds=60, buckets=edges),
    last=forebay.Last.PARTIAL,
)

for name, plan in (("batch of 64", fixed), ("Budget(60 s)", budget)):
    steps = plan.view(steps=12).steps
    print(f"{name:13} clips per step {steps['samples'].tolist()}")
    print(
        f"{'':13} clips x longest clip, seconds: {[round(float(n * t), 1) for n, t in zip(steps['samples'], steps['batch_seconds'])]}"
    )

v = budget.view(steps=40)
print(
    "steps that hold epoch 0:",
    len(
        {
            int(s)
            for s, e in zip(v.samples["step"], v.samples["epoch"])
            if e == 0
        }
    ),
    "; steps(0):",
    budget.steps(0),
)

pipe = forebay.Pipeline(budget, forebay.Audio(rate=8000)).to_torch("cuda:0")
for step, batch in pipe.steps():
    print(
        step, tuple(batch["audio"].shape), "lengths", batch["length"].tolist()
    )
    if step == 2:
        break
