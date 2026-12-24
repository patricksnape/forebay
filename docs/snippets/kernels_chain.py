import torch
import triton
import triton.language as tl

import forebay
from forebay import kernel as K


@triton.jit
def row_mean(x, mean, per_sample, BLOCK: tl.constexpr):
    s = tl.program_id(0).to(tl.int64)
    acc = tl.zeros([BLOCK], tl.float32)
    for c in range(0, per_sample, BLOCK):
        j = c + tl.arange(0, BLOCK)
        acc += tl.load(
            x + s * per_sample + j, mask=j < per_sample, other=0.0
        ).to(tl.float32)
    tl.store(mean + s, tl.sum(acc, 0) / per_sample)


@triton.jit
def subtract(x, mean, out, n, per_sample, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    tl.store(
        out + i,
        tl.load(x + i, mask=m).to(tl.float32)
        - tl.load(mean + i // per_sample, mask=m),
        mask=m,
    )


n, per_sample = K.numel("image"), K.numel("image") // K.samples()
center = [
    forebay.kernel.Kernel(
        row_mean,
        args={
            "x": forebay.kernel.In("image"),
            # scratch, dropped from the batch
            "mean": forebay.kernel.Out(
                "mean", forebay.DType.FLOAT32, (K.samples(),), keep=False
            ),
            "per_sample": per_sample,
        },
        grid=(K.samples(),),
        constexprs={"BLOCK": 512},
    ),
    forebay.kernel.Kernel(
        subtract,
        args={
            "x": forebay.kernel.In("image"),
            "mean": forebay.kernel.In("mean"),  # reads the scratch
            "out": forebay.kernel.Out(
                "centred", forebay.DType.FLOAT32, K.like("image")
            ),
            "n": n,
            "per_sample": per_sample,
        },
        grid=(K.cdiv(n, 1024),),
        constexprs={"BLOCK": 1024},
    ),
]

plan = forebay.Plan(
    forebay.Dataset("data/shapes/ds"), global_batch_size=8, seed=0
)
base = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(forebay.Resize(73), forebay.CenterCrop(64))
    .kernel(*center)
)

for step, batch in base.to_torch("cuda:0").steps():  # torch tensors
    c = batch["centred"]
    zero_mean = c.mean(dim=(1, 2, 3)).abs().max().item() < 1e-3
    assert zero_mean
    kept = "mean" in batch
    assert not kept  # (a scratch output is dropped from the batch)
    print(
        "torch :",
        type(c).__name__,
        tuple(c.shape),
        "means are zero:",
        zero_mean,
        "| scratch kept:",
        kept,
    )
    break
for step, batch in base.to_dlpack(
    0
).steps():  # no array library: forebay's own tensors
    c = batch["centred"]
    print("dlpack:", c)
    zero_mean = (
        torch.from_dlpack(c).mean(dim=(1, 2, 3)).abs().max().item() < 1e-3
    )
    assert zero_mean
    print("       ", zero_mean)
    break

# The same kernels outside a pipeline, on any DLPack array (a test, a notebook):
x = torch.randint(0, 255, (4, 3, 16, 16), dtype=torch.uint8, device="cuda:0")
# samples() counts the draw keys: pass them
out = K.run(center, {"image": x}, draws=range(4))
close = torch.allclose(
    out["centred"],
    x.float() - x.float().mean(dim=(1, 2, 3), keepdim=True),
    atol=0.001,
)
assert close
print(
    "K.run :",
    sorted(out),
    close,
)
