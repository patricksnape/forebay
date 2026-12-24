import triton
import triton.language as tl

import forebay
from forebay import kernel as K
from forebay.kernels.rand import uniform


@triton.jit
def jitter_gain(x, out, draws, per_sample, BLOCK: tl.constexpr):
    s = tl.program_id(0)  # one program row per sample
    # a block of that sample's elements
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    # U[0.5, 1.5), keyed like the built-in ops
    gain = 0.5 + uniform(tl.load(draws + s), 300, 0)
    off = s.to(tl.int64) * per_sample + i
    v = tl.load(x + off, mask=i < per_sample, other=0).to(tl.float32) / 255.0
    tl.store(out + off, v * gain.to(tl.float32), mask=i < per_sample)


# expressions are evaluated per batch, in Rust
per_sample = K.numel("image") // K.samples()
kern = forebay.kernel.Kernel(
    jitter_gain,
    args={
        "x": forebay.kernel.In("image"),  # a batch column, as a pointer
        # a new column, shaped like "image"
        "out": forebay.kernel.Out(
            "bright", forebay.DType.FLOAT32, K.like("image")
        ),
        # each sample's draw key (the plan seed and the sample's use)
        "draws": K.DRAWS,
        "per_sample": per_sample,  # an int32 per batch
    },
    grid=(K.samples(), K.cdiv(per_sample, 1024)),
    constexprs={"BLOCK": 1024},
)

plan = forebay.Plan(
    forebay.Dataset("data/shapes/ds"), global_batch_size=8, seed=0
)
pipe = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(forebay.Resize(73), forebay.CenterCrop(64))
    .kernel(kern)
    .to_torch("cuda:0")
)
for step, batch in pipe.steps():
    x, y = batch["image"], batch["bright"]
    print(sorted(batch))
    print(y.dtype, tuple(y.shape), "from", x.dtype)
    # recover each sample's gain from one pixel
    gain = (y / (x.float() / 255 + 1e-6))[:, 1, 5, 5]
    # the same draw, in NumPy
    expected = 0.5 + forebay.random.uniform(batch["draw"], 300, 0)
    print("gain", [round(g, 3) for g in gain.tolist()][:4])
    matches = max(abs(g - e) for g, e in zip(gain.tolist(), expected)) < 1e-3
    assert matches
    print("matches the keyed draw:", matches)
    break
