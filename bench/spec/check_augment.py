"""Pipeline.transform end to end: (1) an image pipeline with a SimCLR-style augment == the reference
(torchvision op by op, same draws) applied to the same pipeline's unaugmented batches; resumed at
step 5 == the uninterrupted run; (2) Sintel image pairs + flow with RandomScaleCrop / flips: both
images get identical geometry (fused) and the flow == forebay.geometric on the same draws; (3) video
clips: one draw per clip. python bench/spec/check_augment.py IMAGE_LANCE SINTEL_VIEW K400_LANCE"""
import sys

import numpy as np
import torch
import forebay as fb
from forebay import augment as A

img_uri, sintel, k400 = sys.argv[1:4]
SIMCLR = (fb.RandomScaleCrop((160, 160), scale=(0.0, 0.4)), fb.HFlip(0.5), fb.ColorJitter(0.8, 0.8, 0.8, 0.2, p=0.8),
          fb.RandomGrayscale(0.2), fb.GaussianBlur(23, (0.1, 2.0), p=0.5), fb.Normalize(), fb.RandomErasing(0.25))


def take(p, n, start=None):
    it, out = iter(p.steps(start) if start else p), []
    for i, (_, b) in enumerate(it):
        out.append({k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()})
        if i == n - 1:
            break
    it.close()
    return out


# (Fresh pipelines: one derived from an iterated pipeline shares its resume state.)
def base():
    return fb.Pipeline(fb.Plan(fb.Dataset(img_uri), global_batch_size=32, seed=4), fb.Image()).transform(fb.RandomResizedCrop((192, 192)), fb.HFlip())


raw = take(base().to_torch("cuda:0"), 8)
aug = take(base().transform(*SIMCLR).to_torch("cuda:0"), 8)
worst = 0.0
for r, a in zip(raw, aug):
    ref = A.reference(r["image"], SIMCLR, np.asarray(r["draw"]))
    worst = max(worst, (a["image"] - ref).abs().max().item())
    assert a["image"].shape == (32, 3, 160, 160) and a["image"].dtype == torch.float32
print(f"images: augment == torchvision reference on 8 batches (max |diff| {worst:.1e})")
assert worst < 2e-4
res = take(base().transform(*SIMCLR).to_torch("cuda:0"), 3, start=5)
assert all(torch.equal(x["image"], y["image"]) for x, y in zip(aug[5:], res)), "resume differs"
print("images: resumed at step 5 == uninterrupted")

# Sintel pairs + flow: joint geometry.
geo = (fb.RandomScaleCrop((368, 768), scale=(-0.2, 0.6)), fb.HFlip(0.5), fb.VFlip(0.1))
def sp():
    return (fb.Pipeline(fb.Plan(fb.Dataset(sintel), global_batch_size=4, seed=2), fb.Image(column="img1"), fb.Image(column="img2"), fb.Tensor("flow", dtype=fb.DType.FLOAT32, shape=(436, 1024, 2))).transform(fb.Resize((436, 1024)), columns=["img1"]).transform(fb.Resize((436, 1024)), columns=["img2"]))


r = take(sp().to_torch("cuda:0"), 2)
a = take(sp().transform(*geo, fb.ColorJitter(0.3, 0.3, 0.3), columns=("img1", "img2"),
                    targets={"img1": fb.Role.IMAGE, "img2": fb.Role.IMAGE, "flow": fb.Role.VECTOR_FIELD}).to_torch("cuda:0"), 2)
for x, y in zip(r, a):
    pos = np.asarray(x["draw"])
    for c in ("img1", "img2"):
        ref = A.reference(x[c], geo + (fb.ColorJitter(0.3, 0.3, 0.3),), pos)
        assert (y[c] - ref).abs().max().item() < 2e-4, c
    g = fb.geometric.apply(x, geo, {"flow": "vector_field"}, pos)
    assert torch.equal(y["flow"], g["flow"]), "flow differs from forebay.geometric with the same draws"
print("sintel: both images same geometry (== reference), flow == geometric on the same draws")

def vp():
    return fb.Pipeline(fb.Plan(fb.Dataset(k400), global_batch_size=4, seed=3, units=fb.Clips(frames=8, stride=2)),
                       fb.Video()).transform(fb.Resize((128, 128)))


vr = take(vp().to_torch("cuda:0"), 2)
vops = (fb.RandomScaleCrop((112, 112), scale=(0.0, 0.3)), fb.HFlip(0.5), fb.ColorJitter(0.4, 0.4, 0.4, 0.1),
        fb.Normalize())
va = take(vp().transform(*vops).to_torch("cuda:0"), 2)
for x, y in zip(vr, va):
    B, T = x["video"].shape[:2]
    ref = A.reference(x["video"].reshape(B * T, 3, 128, 128), vops, np.asarray(x["draw"]), frames=T)
    assert (y["video"].reshape(B * T, 3, 112, 112) - ref).abs().max().item() < 2e-4
print("video: augment == reference, one draw per clip")
print("ok")
