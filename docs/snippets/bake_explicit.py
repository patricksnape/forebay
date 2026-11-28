import forebay as fb
from forebay.bake import ShortSide

src = fb.Dataset("data/ds")
spec = fb.Image(fb.Codec.JPEG, short_side=128, quality=90)

# dry_run: the cost report only, nothing written.
print(fb.bake(src, "data/by-class", order="class", transcode={"image": spec}, dry_run=True).text())

# The same bake for real, rows grouped by the "class" attribute, downscaled to short side 128.
report = fb.bake(src, "data/by-class", order="class", transcode={"image": spec}, verify=8)
print(report.text())

print(report.rows, "rows;", report.out_bytes // 1024, "KiB written")

# A pipeline with a deterministic resize: the bake stores each image at the size the lane would
# produce, so the baked lane copies pixels 1:1. (plan_bake shows the choice without baking.)
det = fb.Pipeline(fb.Plan(src, batch=64)).image(size=224, crop=fb.Crop.CENTER, crop_resize=256)
specs, lane, notes = fb.plan_bake(det, codec=fb.Codec.JPEG)
print(notes)
print(specs["image"].geometry)
