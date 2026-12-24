"""The `image-kernel` workload's Triton kernel (a module of its own: Triton reads a kernel's source and globals)."""

from __future__ import annotations

from typing import Any

import triton
import triton.language as tl

import forebay
from forebay import kernel as K
from forebay.kernels.rand import uniform


@triton.jit
def jitter_gain(x, out, draws, per_sample, BLOCK: tl.constexpr):  # type: ignore[no-untyped-def]
    s = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    gain = 0.5 + uniform(tl.load(draws + s), 300, 0)
    off = s.to(tl.int64) * per_sample + i
    v = tl.load(x + off, mask=i < per_sample, other=0).to(tl.float32) / 255.0
    tl.store(out + off, v * gain.to(tl.float32), mask=i < per_sample)


def jitter() -> Any:
    """A keyed per-sample gain of `image` into a new float32 column, `bright`."""
    per_sample = K.numel("image") // K.samples()
    return forebay.kernel.Kernel(jitter_gain,
                          args={"x": forebay.kernel.In("image"),
                                "out": forebay.kernel.Out("bright", forebay.DType.FLOAT32, K.like("image")),
                                "draws": K.DRAWS, "per_sample": per_sample},
                          grid=(K.samples(), K.cdiv(per_sample, 1024)), constexprs={"BLOCK": 1024})
