import forebay

# A rule the data cannot meet: 64 distinct labels per batch, but the toy set has
# 4 classes.
bad = (
    forebay.Pipeline(
        forebay.Plan(
            forebay.Dataset("data/ds"),
            global_batch_size=64,
            seed=0,
            window=forebay.StorageWindow(reuse=1, pool_mb=8, block_mb=1),
            rule=forebay.Distinct(),
        )
    )
    .image()
    .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
)
# raise_on=None returns the report; by default check() raises
# forebay.check.CheckFailed on an error.
report = bad.check(print_report=False, raise_on=None)
print(report.text())
print([i.severity.value for i in report], len(report.errors))

# tradeoffs() plans candidate plans without IO and costs them with the pipelined
# model. The model here is object storage at 25 ms per GET, over the primed toy
# set, where reads can be merged (across an object store's 256 KiB gap, set by
# coalesce_kb, as the toy set is local). The files in place would cost one GET
# each, whatever the plan.
src = forebay.Dataset("data/ds")
pipe = (
    forebay.Pipeline(forebay.Plan(src, global_batch_size=32, seed=0))
    .image()
    .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
)
forebay.prime(
    src,
    "data/primed-tr",
    order=pipe,
    transcode={
        "image": forebay.writer.Image(forebay.Codec.JPEG, short_side=80)
    },
)
primed = (
    forebay.Pipeline(
        forebay.Plan(
            forebay.Dataset("data/primed-tr"), global_batch_size=32, seed=0
        )
    )
    .image()
    .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
    .tuned(forebay.Tuning(io=forebay.tuning.IO(coalesce_kb=256)))
)
table = primed.tradeoffs(
    steps=8, print_report=False, latency_ms=25, concurrency=64
)
print(table.text())
