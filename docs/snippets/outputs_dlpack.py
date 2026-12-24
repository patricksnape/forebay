import cupy as cp

import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=16, seed=0)
pipe = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(forebay.RandomResizedCrop(128), forebay.HFlip())
    .to_dlpack(0)
)

for step, batch in pipe.steps():
    # a forebay GpuTensor, which prints its shape, dtype, strides and nbytes
    t = batch["image"]
    print(t)
    # zero-copy, and CuPy's current stream waits for the batch
    x = cp.from_dlpack(t)
    print(type(x).__name__, x.dtype, x.shape, float(x.mean()))
    break
