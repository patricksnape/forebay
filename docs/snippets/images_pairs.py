import forebay

# Two image lanes over one plan: `image` and `other` are two files of the same row (a frame pair).
plan = forebay.Plan(forebay.Dataset("data/sized"), batch=8, seed=0)
pipe = (
    forebay.Pipeline(plan)
    .image(column="image", size=96)
    .image(column="other", size=96, crop=forebay.Crop.NONE)  # each lane has its own crop mode
    .to_torch("cuda:0")
)
for step, batch in pipe:
    print(
        {
            k: tuple(v.shape)
            for k, v in batch.items()
            if k in ("image", "other", "crop", "other.crop")
        }
    )
    break

# Two lanes over the same file make the same random draws, keyed by seed and position, so they get
# the same crop and the same flip.
pipe = (
    forebay.Pipeline(plan)
    .image(column="image", size=96)
    .image(column="same", size=96)
    .to_torch("cuda:0")
)
for step, batch in pipe:
    print(
        "same crop box:",
        bool((batch["crop"] == batch["same.crop"]).all()),
        "; same pixels:",
        bool((batch["image"] == batch["same"]).all()),
    )
    break
