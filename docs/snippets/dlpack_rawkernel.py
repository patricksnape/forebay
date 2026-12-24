import ctypes

import cupy as cp
import numpy as np

import forebay
from forebay import _forebay

plan = forebay.Plan(
    forebay.Dataset("data/shapes/ds"),
    global_batch_size=16,
    seed=0,
    shuffle=forebay.Shuffle.NONE,
)
pipe = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(forebay.Resize(73), forebay.CenterCrop(64))
    .to_dlpack(0)
)
stream = cp.cuda.Stream(non_blocking=True)

# A kernel that takes a bare device pointer: count the bytes above a level.
count_above = cp.RawKernel(
    r"""
extern "C" __global__ void count_above(
    const unsigned char* x, long long n, int level, unsigned int* out) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && x[i] > level) atomicAdd(out, 1u);
}""",
    "count_above",
)

libcuda = ctypes.CDLL("libcuda.so.1")  # the driver API, for "any C library"

for step, batch in pipe.steps():
    with batch["image"].export(stream.ptr) as v:
        n = int(np.prod(v.shape))
        with stream:  # the launch is queued on the export stream
            out = cp.zeros(1, cp.uint32)
            count_above(
                ((n + 255) // 256,),
                (256,),
                (np.uint64(v.ptr), np.int64(n), np.int32(127), out),
            )
        # A driver-API copy to the host goes on the same stream, by raw pointer
        # and stream handle.
        host = np.empty(v.nbytes, np.uint8)
        err = libcuda.cuMemcpyDtoHAsync_v2(
            ctypes.c_void_p(host.ctypes.data),
            ctypes.c_uint64(v.ptr),
            ctypes.c_size_t(v.nbytes),
            ctypes.c_void_p(stream.ptr),
        )
        # waits for the whole device, with no array library
        _forebay.cuda_synchronize(0)
    assert err == 0 and int(out[0]) == int((host > 127).sum())
    print(
        "driver call returned",
        err,
        "| kernel counted",
        int(out[0]),
        "| host copy counts",
        int((host > 127).sum()),
    )
    break
