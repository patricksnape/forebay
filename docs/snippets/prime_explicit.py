import forebay

src = forebay.Dataset("data/ds")
spec = forebay.writer.Image(forebay.Codec.JPEG, short_side=128, quality=90)

# A dry run returns the cost report and writes nothing.
print(
    forebay.prime(
        src,
        "data/by-class",
        order=forebay.priming.ByColumn("class"),
        transcode={"image": spec},
        dry_run=True,
    )
)

# The same prime for real, rows grouped by the "class" attribute, downscaled to
# short side 128.
report = forebay.prime(
    src,
    "data/by-class",
    order=forebay.priming.ByColumn("class"),
    transcode={"image": spec},
    verify=8,
)
print(report)

print(report.rows, "rows;", report.out_bytes // 1024, "KiB written")

# A pipeline with a deterministic resize: the primed dataset stores each image
# at the size the pipeline would produce, so the primed pipeline copies pixels
# 1:1.
# plan_prime shows that choice without priming.
det = forebay.Pipeline(
    forebay.Plan(src, global_batch_size=64), forebay.Image()
).transform(forebay.Resize(256), forebay.CenterCrop(224))
specs, engine, notes = forebay.priming.plan_prime(det, codec=forebay.Codec.JPEG)
print(notes)
print(specs["image"].geometry)
