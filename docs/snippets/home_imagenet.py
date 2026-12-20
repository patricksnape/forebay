import forebay

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# Index the JPEGs where they are: a manifest of their paths, labels from the
# class folders. Nothing is copied.
forebay.index.files(
    "data/imagenet-train",
    "data/imagenet/train/*/*.JPEG",
    fields_from_path=forebay.index.IMAGE_FOLDER,
)
forebay.index.files(
    "data/imagenet-val",
    "data/imagenet/val/*/*.JPEG",
    fields_from_path=forebay.index.IMAGE_FOLDER,
)

# Training: the same transforms as torchvision's, in the same order.
train = (
    forebay.Pipeline(
        forebay.Plan(
            forebay.Dataset("data/imagenet-train"),
            global_batch_size=256,
            seed=0,
        ),
        forebay.Image(),
        forebay.Fields("label"),
    )
    .transform(
        forebay.RandomResizedCrop(224, scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3)),
        forebay.HFlip(),
        forebay.Normalize(MEAN, STD),
    )
    .to_torch("cuda:0")
)
# Evaluation: every image once, the last batch kept whole.
val = (
    forebay.Pipeline(
        forebay.Plan(
            forebay.Dataset("data/imagenet-val"),
            global_batch_size=256,
            seed=0,
            last=forebay.Last.PARTIAL,
        ),
        forebay.Image(),
        forebay.Fields("label"),
    )
    .transform(
        forebay.Resize(256),
        forebay.CenterCrop(224),
        forebay.Normalize(MEAN, STD),
    )
    .to_torch("cuda:0")
)

for epoch in range(2):
    for step, batch in train.epoch(epoch):
        # On cuda:0: images float32 (256, 3, 224, 224), labels int64 (256,).
        images, labels = batch["image"], batch["label"]
        # loss = criterion(model(images), labels); loss.backward(); ...
    seen = sum(len(batch["label"]) for _, batch in val.epoch(0))
    print(f"epoch {epoch} ended at step {step}; validated {seen} images")
