import forebay

# The pipeline from "Read your first batch", reading the indexed JPEGs in place.
pipe = (
    forebay.Pipeline(
        forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0),
        forebay.Image(),
        forebay.Fields("label"),
    )
    .transform(forebay.RandomResizedCrop(224), forebay.HFlip())
    .to_torch("cuda:0")
)

# plan_prime shows what prime_for would do, without IO and without writing
# anything.
specs, engine, notes = forebay.priming.plan_prime(
    pipe, codec=forebay.Codec.JPEG
)
print(notes)

# prime_for writes the rows in the pipeline's epoch-0 read order and the images
# at the size it reads. Naming the codec skips prime_for's own measurement of
# JPEG against FBZC on this machine.
report = forebay.priming.prime_for(
    pipe, "data/primed", codec=forebay.Codec.JPEG, verify=8
)
print(report)
print(
    f"source {report.source_bytes / 1e6:.1f} MB -> primed {report.out_bytes / 1e6:.1f} MB"
)

# The GET requests and MB that one epoch (4 steps of 64) issues, as the
# pipeline would read it.
sql = "SELECT SUM(gets) AS gets, SUM(fetched) / 1e6 AS mb FROM steps"
fast = report.pipeline
for name, p in (("in place", pipe), ("primed", fast)):
    (row,) = p.view(steps=4).sql(sql)
    print(f"{name:9} {row['gets']:5.0f} GETs {row['mb']:5.2f} MB")

# report.pipeline is the same pipeline reading the primed dataset.
for step, batch in fast.steps():
    print(
        step,
        tuple(batch["image"].shape),
        batch["image"].dtype,
        tuple(batch["label"].shape),
    )
    if step == 1:
        break
