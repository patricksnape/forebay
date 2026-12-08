import forebay

forebay.index.files("data/ds", "data/images/**/*.jpg", label="parent")
dataset = forebay.Dataset("data/ds")
plan = forebay.Plan(dataset, batch=64, seed=0)
pipe = (
    forebay.Pipeline(plan)
    .image()
    .transform(forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize())
    .to_numpy()
)

for step, batch in pipe.epoch(0):
    images, labels = batch["image"], batch["label"]
    print(step, images.shape, images.dtype, labels.shape, labels.dtype)
    break
