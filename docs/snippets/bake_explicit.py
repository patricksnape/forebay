import forebay
from forebay.bake import ShortSide

src = forebay.Dataset("data/ds")
spec = forebay.Image(forebay.Codec.JPEG, short_side=128, quality=90)

# dry_run: the cost report only, nothing written.
print(forebay.bake(src, "data/by-class", order="class", transcode={"image": spec}, dry_run=True).text())

# The same bake for real, rows grouped by the "class" attribute, downscaled to short side 128.
report = forebay.bake(src, "data/by-class", order="class", transcode={"image": spec}, verify=8)
print(report.text())

print(report.rows, "rows;", report.out_bytes // 1024, "KiB written")

# A pipeline with a deterministic resize: the bake stores each image at the size the lane would
# produce, so the baked lane copies pixels 1:1. (plan_bake shows the choice without baking.)
det = forebay.Pipeline(forebay.Plan(src, batch=64)).image(size=224, crop=forebay.Crop.CENTER, crop_resize=256)
specs, lane, notes = forebay.plan_bake(det, codec=forebay.Codec.JPEG)
print(notes)
print(specs["image"].geometry)
