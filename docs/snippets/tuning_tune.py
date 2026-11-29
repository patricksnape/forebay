import forebay

pipe = (forebay.Pipeline(forebay.Plan(forebay.Dataset("data/ds"), batch=64, seed=0))
        .image(size=224).to_torch("cuda:0"))

# Start from a deliberately small thread count so the sweep has something to find. A small grid and
# short runs keep this quick; forebay.tune(pipe) alone sweeps default_grid(pipe) from the defaults.
report = forebay.tune(pipe, grid={"threads": [2, 4, 8], "staging_buffers": [3, 6]}, start=forebay.Tuning(threads=2),
                 batches=20, warmup=4, repeats=2, min_seconds=0.3)
print(report.text())

# Save the machine profile; load it where the job runs.
path = report.tuning.save("data/tuning.json", note="toy images, this machine")
print(open(path).read())
loaded = forebay.Tuning.load(path)
print(loaded)

# Use it: tuning= on the output, or Pipeline.tuned on a finished pipeline. The tuning's loader knobs
# (threads, lookahead, ...) win over the arguments given to to_torch.
plan = forebay.Plan(forebay.Dataset("data/ds"), batch=64, seed=0)
a = forebay.Pipeline(plan).image(size=224).to_torch("cuda:0", threads=2, tuning=loaded)
b = pipe.tuned(loaded)
for name, p in (("to_torch(tuning=)", a), ("tuned()", b)):
    for step, batch in p:
        print(name, tuple(batch["image"].shape))
        break
