"""Kernels of test_native_delivery.py (triton compiles functions defined in a file)."""

import triton
import triton.language as tl

from forebay.kernels.rand import uniform


@triton.jit
def gain(x, label, table, draws, out, seen, per, BLOCK: tl.constexpr):
    s = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    y = tl.load(label + s)
    g = tl.load(table + (y % 4)) + uniform(tl.load(draws + s), 300, 0)
    off = s.to(tl.int64) * per + i
    v = tl.load(x + off, mask=i < per, other=0).to(tl.float32)
    tl.store(out + off, v * g.to(tl.float32), mask=i < per)
    tl.store(seen + s, y.to(tl.int64))


@triton.jit
def block_sum(x, out, n, BLOCK: tl.constexpr):
    acc = tl.zeros([BLOCK], tl.float32)
    for c in range(0, n, BLOCK):
        j = c + tl.arange(0, BLOCK)
        acc += tl.load(x + j, mask=j < n, other=0.0)
    tl.store(out, tl.sum(acc, 0))
