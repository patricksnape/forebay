import numpy as np

import forebay
from forebay import writer

masks = [np.zeros((64, 64), dtype=np.float32) for _ in range(4)]
schema = {
    "mask": writer.Tensor(
        forebay.DType.FLOAT32, (64, 64), codec=forebay.Codec.FBZC
    )
}
writer.write("data/masks", schema, [{"mask": masks}])

plan = forebay.Plan(
    forebay.Dataset("data/masks"),
    global_batch_size=4,
    shuffle=forebay.Shuffle.NONE,
)
pipe = (
    forebay.Pipeline(plan)
    .tensor("mask", forebay.DType.FLOAT32, (64, 64))
    .to_numpy()
)
for step, batch in pipe.epoch(0):
    print(batch["mask"].shape, float(batch["mask"].sum()))
