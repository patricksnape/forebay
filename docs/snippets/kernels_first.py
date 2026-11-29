import triton
import triton.language as tl

import forebay
from forebay import kernel as K
from forebay.kernels.rand import uniform


@triton.jit
def jitter_gain(x, out, seed, positions, per_sample, BLOCK: tl.constexpr):
    s = tl.program_id(0)                                  # one program row per sample
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)    # a block of that sample's elements
    gain = 0.5 + uniform(seed, tl.load(positions + s), 300, 0)   # U[0.5, 1.5), keyed like the built-in ops
    off = s.to(tl.int64) * per_sample + i
    v = tl.load(x + off, mask=i < per_sample, other=0).to(tl.float32) / 255.0
    tl.store(out + off, v * gain.to(tl.float32), mask=i < per_sample)


per_sample = K.numel("image") // K.samples()              # expressions are evaluated per batch, in Rust
kern = forebay.Kernel(
    jitter_gain,
    args={"x": forebay.In("image"),                                         # a batch column, as a pointer
          "out": forebay.Out("bright", forebay.DType.FLOAT32, K.like("image")),  # a new column, shaped like "image"
          "seed": K.SEED, "positions": K.POSITIONS,                    # the plan seed, each sample's position
          "per_sample": per_sample},                                   # an int32 per batch
    grid=(K.samples(), K.cdiv(per_sample, 1024)),
    constexprs={"BLOCK": 1024},
)

plan = forebay.Plan(forebay.Dataset("data/shapes/ds"), batch=8, seed=0)
pipe = forebay.Pipeline(plan).image(size=64, crop=forebay.Crop.CENTER).kernel(kern).to_torch("cuda:0")
for step, batch in pipe:
    x, y = batch["image"], batch["bright"]
    print(sorted(batch))
    print(y.dtype, tuple(y.shape), "from", x.dtype)
    gain = (y / (x.float() / 255 + 1e-6))[:, 1, 5, 5]               # recover each sample's gain from one pixel
    expected = 0.5 + forebay.geometric.uniform(0, batch["position"], 300, 0)   # the same draw, in NumPy
    print("gain", [round(g, 3) for g in gain.tolist()][:4])
    print("matches the keyed draw:", max(abs(g - e) for g, e in zip(gain.tolist(), expected)) < 1e-3)
    break
