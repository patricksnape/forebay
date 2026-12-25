import forebay

# A sample is 2 to 6 images of one label, and a step at most 24 images. All
# the images of a step have one of three sizes.
plan = forebay.Plan(
    forebay.Dataset("data/ds"),
    global_batch_size=8,
    seed=0,
    units=forebay.RandomRows("label", count=(2, 6), max_rows=24),
    batching=forebay.RandomSize([(96, 96), (64, 96), (48, 96)]),
)
pipe = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    .transform(
        # A box of the output's shape, so that nothing is stretched.
        forebay.RandomResizedCrop(None, scale=(0.4, 1.0), ratio=None),
        # Seven samples in ten change colour as a whole, the others image by image.
        forebay.ColorJitter(0.5, 0.5, 0.5, 0.1, p=0.9, same_in_sample=0.7),
        forebay.Normalize((0.0,) * 3, (1.0,) * 3),
    )
    .to_torch("cuda:0")
)
for _, (step, batch) in zip(range(4), pipe.steps()):
    print(
        step,
        tuple(batch["image"].shape),
        "labels",
        batch["label"][:, 0].tolist(),
    )
