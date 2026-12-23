import forebay

dataset = forebay.index.files(
    "data/imagenet-train",
    "data/imagenet/train/*/*.JPEG",
    fields_from_path=forebay.index.IMAGE_FOLDER,
).dataset
plan = forebay.Plan(dataset, global_batch_size=256, seed=0)

train = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    .transform(
        forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize()
    )
    .to_torch("cuda:0")
)

for step, batch in train.epoch(0):
    images, labels = batch["image"], batch["label"]
    print(images.shape, labels.shape)
    break
