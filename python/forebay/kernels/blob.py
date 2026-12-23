"""FBZC blob filters on the GPU (Triton ports of forebay-gpu's unshuffle.cu).

Launched from Rust
after nvCOMP's batched zstd decompression:

- blob_unshuffle: byte un-shuffle; each input row holds all elements' byte 0, then all byte 1, ...
  (`elem` planes of `n` bytes); the output row gets the elements back in order. Grid
  (ceil(n / BLOCK), rows).
- rows_gather: rows of a pool of equal rows, by number, one after another. Grid (ceil(n / BLOCK),
  rows); `n` elements a row.
- blob_unfilter_rgb8: undo forebay_codec's Rgb8 filter in place: stored bytes are (R - G, G, B - G)
  minus the row above (mod 256); a running sum down each column restores them, adding G back gives
  RGB. Grid (ceil(max width / BLOCK), images); descriptors are the Rgb8Image array (16 bytes: u64
  offset, i32 width, i32 height) read as int64 / int32 views."""

import triton
import triton.language as tl


@triton.jit
def blob_unshuffle(inp, out, n, elem, in_stride, out_stride, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row = tl.program_id(1).to(tl.int64)
    live = i < n
    src = inp + row * in_stride
    dst = out + row * out_stride + i * elem
    for k in range(0, elem):
        tl.store(dst + k, tl.load(src + k * n + i, mask=live, other=0), mask=live)


@triton.jit
def rows_gather(pool, index, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.program_id(1).to(tl.int64)
    live = i < n
    x = tl.load(pool + tl.load(index + slot) * n + i, mask=live)
    tl.store(out + slot * n + i, x, mask=live)


@triton.jit
def blob_unfilter_rgb8(base, d64, d32, BLOCK: tl.constexpr):
    img = tl.program_id(1).to(tl.int64)
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    off = tl.load(d64 + img * 2)
    w = tl.load(d32 + img * 4 + 2)
    h = tl.load(d32 + img * 4 + 3)
    live = x < w
    p = base + off + 3 * x.to(tl.int64)
    stride = 3 * w.to(tl.int64)
    r = tl.zeros([BLOCK], tl.int32)
    g = tl.zeros([BLOCK], tl.int32)
    b = tl.zeros([BLOCK], tl.int32)
    for y in range(0, h):
        q = p + y * stride
        r = (r + tl.load(q, mask=live, other=0).to(tl.int32)) & 0xFF
        g = (g + tl.load(q + 1, mask=live, other=0).to(tl.int32)) & 0xFF
        b = (b + tl.load(q + 2, mask=live, other=0).to(tl.int32)) & 0xFF
        tl.store(q, ((r + g) & 0xFF).to(tl.uint8), mask=live)
        tl.store(q + 1, g.to(tl.uint8), mask=live)
        tl.store(q + 2, ((b + g) & 0xFF).to(tl.uint8), mask=live)
