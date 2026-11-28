import forebay as fb

# A rule the data cannot meet: 64 distinct labels per batch, but the toy set has 4 classes.
bad = fb.Pipeline(fb.Plan(fb.Dataset("data/ds"), batch=64, seed=0, window=fb.Window(reuse=1, pool_mb=8, block_mb=1),
                          rule=fb.Distinct())).image(size=64)
report = bad.check(print_report=False)
print(report.text())
print([i.severity.value for i in report], len(report.errors))

# Candidate plans, planned without IO and costed with the pipelined model. Modelled as object
# storage (25 ms per GET) and on the baked toy set, where reads can be merged: the files in
# place cost one GET each whatever the plan.
src = fb.Dataset("data/ds")
pipe = fb.Pipeline(fb.Plan(src, batch=32, seed=0)).image(size=64)
fb.bake(src, "data/baked-tr", order=pipe, transcode={"image": fb.Image(fb.Codec.JPEG, short_side=80)})
baked = fb.Pipeline(fb.Plan(fb.Dataset("data/baked-tr"), batch=32, seed=0)).image(size=64)
table = baked.tradeoffs(steps=8, print_report=False, latency_ms=25, concurrency=64)
print(table.text())
