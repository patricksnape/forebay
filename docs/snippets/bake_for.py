import forebay

# The pipeline from "Your first pipeline", reading the indexed JPEGs in place.
pipe = forebay.Pipeline(forebay.Plan(forebay.Dataset("data/ds"), batch=64, seed=0)).image(size=224).to_torch("cuda:0")

# What would bake_for do? No IO, nothing written.
specs, lane, notes = forebay.plan_bake(pipe, codec=forebay.Codec.JPEG)
print(notes)

# Bake it: rows in the pipeline's epoch-0 read order, images at the size it reads. The codec is named
# here to skip bake_for's own measurement of JPEG against FBZC on this machine.
report = forebay.bake_for(pipe, "data/baked", codec=forebay.Codec.JPEG, verify=8)
print(report.text())
print(f"source {report.source_bytes / 1e6:.1f} MB -> baked {report.out_bytes / 1e6:.1f} MB")

# What one epoch (4 steps of 64) reads: GET requests and MB fetched, as the lane would issue them.
sql = "SELECT SUM(gets) AS gets, SUM(fetched) / 1e6 AS mb FROM steps"
fast = report.pipeline
for name, p in (("in place", pipe), ("baked", fast)):
    (row,) = p.plan_view(steps=4).sql(sql)
    print(f"{name:9} {row['gets']:5.0f} GETs {row['mb']:5.2f} MB")

# report.pipeline is the same pipeline reading the bake.
for step, batch in fast:
    print(step, tuple(batch["image"].shape), batch["image"].dtype, tuple(batch["label"].shape))
    if step == 1:
        break
