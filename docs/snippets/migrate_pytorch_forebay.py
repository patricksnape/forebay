# The same recipe in forebay: the lane does decode + RandomResizedCrop + flip, one fused stage does the rest.
import torch

import forebay

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
plan = forebay.Plan(forebay.Dataset("data/ds"), batch=64, seed=0)                  # data/ds: index_files(..., label="parent")
pipe = (forebay.Pipeline(plan)
        .image(size=64)                                                  # RandomResizedCrop(64) + RandomHorizontalFlip
        .augment(forebay.ColorJitter(0.4, 0.4, 0.4, 0.1), forebay.Normalize(MEAN, STD))
        .to_torch("cuda:0"))

print(len(pipe), "steps per epoch;", pipe.attributes().names["class"])
for epoch in range(2):
    labels = []
    for step, batch in pipe.epoch(epoch):
        x = batch["image"]
        labels.append(batch["label"])
    print("epoch", epoch, tuple(x.shape), x.dtype, x.device, "mean %.2f std %.2f" % (x.mean(), x.std()),
          "labels", torch.cat(labels).bincount().tolist())
print("batch keys:", sorted(batch))
