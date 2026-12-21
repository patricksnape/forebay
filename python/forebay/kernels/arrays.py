"""Layout kernels of the stage executors.

array_copy: a strided array (up to 6 dims, element
strides) into a contiguous buffer, ESIZE bytes per element (the executors make strided inputs
contiguous on their stream with it)."""

import triton
import triton.language as tl


@triton.jit
def array_copy(src, dst, n, d1, d2, d3, d4, d5, s0, s1, s2, s3, s4, s5, ESIZE, BLOCK: tl.constexpr):
    i = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    live = i < n
    r = i
    i5 = r % d5
    r = r // d5
    i4 = r % d4
    r = r // d4
    i3 = r % d3
    r = r // d3
    i2 = r % d2
    r = r // d2
    i1 = r % d1
    i0 = r // d1
    off = i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3 + i4 * s4 + i5 * s5
    for k in range(0, ESIZE):
        tl.store(dst + i * ESIZE + k, tl.load(src + off * ESIZE + k, mask=live, other=0), mask=live)
