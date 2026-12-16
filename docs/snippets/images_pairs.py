import forebay

# Two image lanes over one plan: `image` and `other` are two files of the same
# row (a frame pair).
plan = forebay.Plan(forebay.Dataset("data/sized"), global_batch_size=8, seed=0)
pipe = (
    forebay.Pipeline(plan)
    .image(column="image")
    .transform(forebay.RandomResizedCrop(96), forebay.HFlip())
    .image(column="other")
    # each lane has its own crop mode
    .transform(forebay.Resize((96, 96)), columns=["other"])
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

# Two lanes over the same file make the same random draws, keyed by seed and
# position, so they get the same crop and the same flip.
pipe = (
    forebay.Pipeline(plan)
    .image(column="image")
    .transform(forebay.RandomResizedCrop(96), forebay.HFlip())
    .image(column="same")
    .transform(forebay.RandomResizedCrop(96), forebay.HFlip(), columns=["same"])
    .to_torch("cuda:0")
)
for step, batch in pipe:
    same_crop = bool((batch["crop"] == batch["same.crop"]).all())
    assert same_crop
    same_pixels = bool((batch["image"] == batch["same"]).all())
    assert same_pixels
    print(
        "same crop box:",
        same_crop,
        "; same pixels:",
        same_pixels,
    )
    break
