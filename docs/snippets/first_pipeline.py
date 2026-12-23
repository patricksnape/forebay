# --8<-- [start:index]
import forebay

forebay.index.files(
    "data/ds",
    "data/images/**/*.jpg",
    fields_from_path=forebay.index.IMAGE_FOLDER,
)
# --8<-- [end:index]

# --8<-- [start:plan]
dataset = forebay.Dataset("data/ds")
plan = forebay.Plan(dataset, global_batch_size=64, seed=0)
# --8<-- [end:plan]

# --8<-- [start:pipeline]
pipe = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    .transform(
        forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize()
    )
    .to_numpy()
)
# --8<-- [end:pipeline]

# --8<-- [start:batch]
for step, batch in pipe.epoch(0):
    images, labels = batch["image"], batch["label"]
    print(step, images.shape, images.dtype, labels.shape, labels.dtype)
    break
# --8<-- [end:batch]
