# The same recipe in forebay. The Image source decodes, then does the random
# resized crop and the flip, and one fused stage does the rest.
import torch

import forebay

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# data/ds is the toy ImageFolder, indexed with index.files(...,
# fields_from_path=forebay.index.IMAGE_FOLDER).
plan = forebay.Plan(
    forebay.Dataset("data/ds"),
    global_batch_size=64,
    seed=0,
    last=forebay.Last.DROP,
)
pipe = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    .transform(
        forebay.RandomResizedCrop(64),
        forebay.HFlip(),
        forebay.ColorJitter(0.4, 0.4, 0.4, 0.1),
        forebay.Normalize(MEAN, STD),
    )
    .to_torch("cuda:0")
)

print(
    pipe.plan.steps(0),
    "steps per epoch;",
    pipe.plan.attributes().names["class"],
)
for epoch in range(2):
    labels = []
    for step, batch in pipe.epoch(epoch):
        x = batch["image"]
        labels.append(batch["label"])
    print(
        "epoch",
        epoch,
        tuple(x.shape),
        x.dtype,
        x.device,
        "mean %.2f std %.2f" % (x.mean(), x.std()),
        "labels",
        torch.cat(labels).bincount().tolist(),
    )
print("batch keys:", sorted(batch))
