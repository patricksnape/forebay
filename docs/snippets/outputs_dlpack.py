import cupy as cp

import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), batch=16, seed=0)
pipe = forebay.Pipeline(plan).image(size=128).to_dlpack(0)

for step, batch in pipe:
    t = batch["image"]                      # forebay GpuTensor: shape, dtype, strides, nbytes
    print(t)
    x = cp.from_dlpack(t)                   # zero-copy; CuPy's current stream waits for the batch
    print(type(x).__name__, x.dtype, x.shape, float(x.mean()))
    break
