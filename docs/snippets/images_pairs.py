import forebay

# Two image sources over one plan: `image` and `other` are two files of the same
# row (a frame pair).
plan = forebay.Plan(forebay.Dataset("data/sized"), global_batch_size=8, seed=0)
pipe = (
    forebay.Pipeline(plan, forebay.Image("image"), forebay.Image("other"))
    .transform(
        forebay.RandomResizedCrop(96), forebay.HFlip(), columns=["image"]
    )
    # each image has its own crop mode
    .transform(forebay.Resize((96, 96)), columns=["other"])
    .to_torch("cuda:0")
)
for step, batch in pipe.steps():
    print(
        {
            k: tuple(v.shape)
            for k, v in batch.items()
            if k in ("image", "other", "crop", "other_crop")
        }
    )
    break

# Two images of the same file make the same random draws, keyed by seed and
# position, so they get the same crop and the same flip.
pipe = (
    forebay.Pipeline(plan, forebay.Image("image"), forebay.Image("same"))
    .transform(
        forebay.RandomResizedCrop(96), forebay.HFlip(), columns=["image"]
    )
    .transform(forebay.RandomResizedCrop(96), forebay.HFlip(), columns=["same"])
    .to_torch("cuda:0")
)
for step, batch in pipe.steps():
    same_crop = bool((batch["crop"] == batch["same_crop"]).all())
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
