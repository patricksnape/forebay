import cupy as cp

import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), batch=16, seed=0)
pipe = forebay.Pipeline(plan).image(size=128).to_dlpack(0)
stream = cp.cuda.Stream(non_blocking=True)  # your stream (PyCUDA, Numba, a C library: any CUstream)

for step, batch in pipe:
    with batch["image"].export(stream.ptr) as v:   # `stream` waits for the batch; no host sync
        print(hex(v.ptr), v.shape, v.strides, v.dtype, v.nbytes)
        # Raw pointer for your own kernels, or any __cuda_array_interface__ consumer:
        with stream:
            total = cp.asarray(v).sum(dtype=cp.int64)   # queued on `stream`
    # Leaving the block hands the buffer back to forebay once the work queued on `stream` is done.
    print(int(total))
    break
