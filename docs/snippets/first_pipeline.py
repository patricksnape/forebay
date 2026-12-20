import forebay

forebay.index.files(
    "data/ds",
    "data/images/**/*.jpg",
    fields_from_path=forebay.index.IMAGE_FOLDER,
)
dataset = forebay.Dataset("data/ds")
plan = forebay.Plan(dataset, global_batch_size=64, seed=0)
pipe = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    .transform(
        forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize()
    )
    .to_numpy()
)

for step, batch in pipe.epoch(0):
    images, labels = batch["image"], batch["label"]
    print(step, images.shape, images.dtype, labels.shape, labels.dtype)
    break
