import cupy as cp

import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=16, seed=0)
pipe = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(forebay.RandomResizedCrop(128), forebay.HFlip())
    .to_dlpack(0)
)
# Your own stream. Any CUstream works, from PyCUDA, Numba or a C library.
stream = cp.cuda.Stream(non_blocking=True)

for step, batch in pipe.steps():
    # `stream` waits for the batch, with no host synchronisation.
    with batch["image"].export(stream.ptr) as v:
        print(hex(v.ptr), v.shape, v.strides, v.dtype, v.nbytes)
        # A raw pointer for your own kernels, or for any
        # __cuda_array_interface__ consumer.
        with stream:
            total = cp.asarray(v).sum(dtype=cp.int64)  # queued on `stream`
    # Leaving the block hands the buffer back to forebay once the work queued on
    # `stream` is done.
    print(int(total))
    break
