import forebay

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# Index the JPEGs where they are, once: a manifest in data/imagenet-train of
# their paths (the "image" column) and their labels from the class folders
# (the "label" column). Nothing is copied. A later run opens the same
# manifest with forebay.Dataset("data/imagenet-train").
dataset = forebay.index.files(
    "data/imagenet-train",
    "data/imagenet/train/*/*.JPEG",
    fields_from_path=forebay.index.IMAGE_FOLDER,
).dataset

# The same transforms as torchvision's, in the same order.
train = (
    forebay.Pipeline(
        # The plan picks the rows of every step, from the seed.
        forebay.Plan(
            dataset,
            global_batch_size=256,
            seed=0,
        ),
        # Each source reads one column, by name, at the plan's rows, and
        # delivers it under that name. Their order does not matter.
        forebay.Image("image"),  # batch["image"]
        forebay.Fields("label"),  # batch["label"]
    )
    .transform(
        forebay.RandomResizedCrop(224, scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3)),
        forebay.HFlip(),
        forebay.Normalize(MEAN, STD),
    )
    .to_torch("cuda:0")
)

for epoch in range(2):
    for step, batch in train.epoch(epoch):
        # On cuda:0: images float32 (256, 3, 224, 224), labels int64 (256,).
        images, labels = batch["image"], batch["label"]
        # loss = criterion(model(images), labels); loss.backward(); ...
    print(f"epoch {epoch} ended at step {step}")
