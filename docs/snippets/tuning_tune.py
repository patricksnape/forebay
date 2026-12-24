import forebay

pipe = (
    forebay.Pipeline(
        forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0),
        forebay.Image(),
    )
    .transform(forebay.RandomResizedCrop(224), forebay.HFlip())
    .to_torch("cuda:0")
)

# Start from a deliberately small thread count, so that the sweep has something
# to find. A small grid and short runs keep this quick. forebay.tune(pipe) alone
# sweeps default_grid(pipe) from the defaults.
report = forebay.tune(
    pipe,
    grid={"loader.threads": [2, 4, 8], "image.staging_buffers": [3, 6]},
    start=forebay.Tuning(loader=forebay.tuning.Loader(threads=2)),
    batches=20,
    warmup=4,
    repeats=2,
    min_seconds=0.3,
)
print(report)

# Save the machine profile, and load it where the job runs.
path = report.tuning.save("data/tuning.json", note="toy images, this machine")
print(open(path).read())
loaded = forebay.Tuning.load(path)
print(loaded)

# Use it with tuning= on the output, or with Pipeline.tuned on a finished
# pipeline.
plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0)
a = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(forebay.RandomResizedCrop(224), forebay.HFlip())
    .to_torch("cuda:0", tuning=loaded)
)
b = pipe.tuned(loaded)
for name, p in (("to_torch(tuning=)", a), ("tuned()", b)):
    for step, batch in p.steps():
        print(name, tuple(batch["image"].shape))
        break
