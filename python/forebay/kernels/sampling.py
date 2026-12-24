"""The sampling that the kernels share: an output pixel's source point and its bilinear value.

PyTorch's `grid_sample` with zero padding, on coordinates in pixels (pixel `i` spans `[i, i + 1)`).
Coordinates are float32: float64 runs at a small fraction of its speed on most GPUs, and the
difference is far below one level.

Every rounding and fused multiply-add is spelled out, not left to the compiler, so that
`forebay_augment::sampling` gives the same bits on the CPU."""

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def mapped(m, x, y):
    """The points (x, y) through the 2 x 3 float32 map at m."""
    u = tl.math.fma(tl.load(m + 0), x, libdevice.mul_rn(tl.load(m + 1), y))
    v = tl.math.fma(tl.load(m + 3), x, libdevice.mul_rn(tl.load(m + 4), y))
    return libdevice.add_rn(u, tl.load(m + 2)), libdevice.add_rn(v, tl.load(m + 5))


@triton.jit
def within(x, y, W, H):
    """Whether the points (x, y) lie in a W x H image."""
    return (x >= 0.0) & (x < W.to(tl.float32)) & (y >= 0.0) & (y < H.to(tl.float32))


@triton.jit
def _tap(plane, xi, yi, W, H, s_w, s_h, live):
    ok = live & (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
    v = tl.load(plane + yi.to(tl.int64) * s_h + xi.to(tl.int64) * s_w, mask=ok, other=0)
    return v.to(tl.float32)


@triton.jit
def nearest(plane, x, y, W, H, s_w, s_h, live):
    """The pixel under each point (x, y) of a plane with strides s_h, s_w (0 outside it)."""
    xi = tl.floor(x).to(tl.int32)
    yi = tl.floor(y).to(tl.int32)
    return _tap(plane, xi, yi, W, H, s_w, s_h, live)


@triton.jit
def bilinear(plane, x, y, W, H, s_w, s_h, live):
    """The plane's bilinear value at each point (x, y), in the plane's units."""
    ix = libdevice.sub_rn(x, 0.5)
    iy = libdevice.sub_rn(y, 0.5)
    x0f = tl.floor(ix)
    y0f = tl.floor(iy)
    x0 = x0f.to(tl.int32)
    y0 = y0f.to(tl.int32)
    wx = libdevice.sub_rn(ix, x0f)
    wy = libdevice.sub_rn(iy, y0f)
    vx = libdevice.sub_rn(1.0, wx)
    vy = libdevice.sub_rn(1.0, wy)
    v00 = _tap(plane, x0, y0, W, H, s_w, s_h, live)
    v01 = _tap(plane, x0 + 1, y0, W, H, s_w, s_h, live)
    v10 = _tap(plane, x0, y0 + 1, W, H, s_w, s_h, live)
    v11 = _tap(plane, x0 + 1, y0 + 1, W, H, s_w, s_h, live)
    v = libdevice.mul_rn(v01, libdevice.mul_rn(wx, vy))
    v = tl.math.fma(v00, libdevice.mul_rn(vx, vy), v)
    v = tl.math.fma(v10, libdevice.mul_rn(vx, wy), v)
    return tl.math.fma(v11, libdevice.mul_rn(wx, wy), v)
