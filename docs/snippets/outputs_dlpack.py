import cupy as cp

import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=16, seed=0)
pipe = (
    forebay.Pipeline(plan)
    .image()
    .transform(forebay.RandomResizedCrop(128), forebay.HFlip())
    .to_dlpack(0)
)

for step, batch in pipe:
    t = batch["image"]  # a forebay GpuTensor, which prints its shape, dtype, strides and nbytes
    print(t)
    x = cp.from_dlpack(t)  # zero-copy, and CuPy's current stream waits for the batch
    print(type(x).__name__, x.dtype, x.shape, float(x.mean()))
    break
