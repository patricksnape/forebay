"""Sintel on the column model: forebay.index.table pairs (frames shared between pairs, the .flo payload at
offset 12 as raw float32), two image lanes + a flow tensor declared a vector field of img1, joint transforms
(RandomScale + flips + RandomCrop, RAFT semantics). No-aug batches == the files (PNG pixels, .flo floats);
augmented flow stays consistent with the images (warping img2 by it matches img1 as well as before
augmenting, far better than mismatched pairs); deterministic and resumable.
python bench/spec/check_sintel.py SINTEL_TRAINING SCRATCH"""
import glob
import os
import shutil
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import forebay as fb

train, scratch = sys.argv[1:3]
root = os.path.join(scratch, "sintel")
shutil.rmtree(root, ignore_errors=True)
os.makedirs(root)
rows = []
for pas in ("clean", "final"):
    for scene in sorted(os.listdir(os.path.join(train, pas))):
        fr = sorted(glob.glob(os.path.join(train, pas, scene, "*.png")))
        for i in range(len(fr) - 1):
            rows.append({"img1": fr[i], "img2": fr[i + 1],
                         "flow": os.path.join(train, "flow", scene, os.path.basename(fr[i])[:-4] + ".flo"),
                         "pass": pas, "scene": scene})
flow_kind = fb.kinds.Kind(fb.Codec.RAW, fb.DType.FLOAT32, (436, 1024, 2))
fb.index.table(root, rows, file_columns={"img1": fb.index.File(), "img2": fb.index.File(), "flow": fb.index.File(offset=12, kind=flow_kind)})
print(f"{len(rows)} pairs; kinds:", {k: v.codec for k, v in fb.kinds.kinds(fb.Dataset(root)).items()})


def pipe(aug=True, **plan):
    p = (fb.Pipeline(fb.Plan(fb.Dataset(root), global_batch_size=4, seed=0, **plan), fb.Image(column="img1", dct_scaling=False), fb.Image(column="img2", dct_scaling=False), fb.Tensor("flow", dtype=fb.DType.FLOAT32, shape=(436, 1024, 2), role=fb.Role.VECTOR_FIELD, belongs_to="img1")).transform(fb.Resize((436, 1024)), columns=["img1"]).transform(fb.Resize((436, 1024)), columns=["img2"]).tuned(fb.Tuning(image=fb.tuning.Image(staging_mb=96))))
    if aug:
        p = p.transform(fb.RandomScale((2**-0.2, 2**0.6), stretch=2**0.2, stretch_p=0.8, p=0.8, margin=8), fb.RandomCrop((368, 768)), fb.HFlip(0.5), fb.VFlip(0.1))
    return p.to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=8)))


def take(p, n, start=None):
    out = []
    for i, (_, b) in enumerate(p.steps(start_step=start)):
        out.append({k: v.clone() if torch.is_tensor(v) else v for k, v in b.items()})
        if i == n - 1:
            break
    return out


raw = take(pipe(aug=False), 3)
for b in raw:
    for j, r in enumerate(b["row"]):
        im = cv2.imread(rows[r]["img1"], cv2.IMREAD_COLOR)[..., ::-1].transpose(2, 0, 1)
        assert np.array_equal(b["img1"][j].cpu().numpy(), im), "img1 != PNG"
        fl = np.fromfile(rows[r]["flow"], np.float32, offset=12).reshape(436, 1024, 2)
        assert np.array_equal(b["flow"][j].cpu().numpy(), fl), "flow != .flo"
print("no aug: img1 == PNG pixels, flow == .flo payload (exact)")


def warp_err(b, shuffle=False):
    """Mean |img1 - img2 sampled at p + flow(p)| over in-bounds pixels."""
    a, c, f = b["img1"].float(), b["img2"].float(), b["flow"].float()
    if shuffle:
        c = c.roll(1, 0)
    B, _, H, W = a.shape
    yy, xx = torch.meshgrid(torch.arange(H, device=a.device), torch.arange(W, device=a.device), indexing="ij")
    x = xx[None] + f[..., 0] + 0.5
    y = yy[None] + f[..., 1] + 0.5
    grid = torch.stack([x / W * 2 - 1, y / H * 2 - 1], -1)
    w = F.grid_sample(c, grid, mode="bilinear", align_corners=False)
    ok = ((grid.abs() < 1).all(-1))[:, None].expand_as(a)
    return (a - w).abs()[ok].mean().item()


aug = take(pipe(), 6)
assert aug[0]["img1"].shape == (4, 3, 368, 768) and aug[0]["flow"].shape == (4, 368, 768, 2)
e_raw = np.mean([warp_err(b) for b in raw])
e_aug = np.mean([warp_err(b) for b in aug])
e_bad = np.mean([warp_err(b, shuffle=True) for b in aug])
print(f"warp error: no aug {e_raw:.1f}, augmented {e_aug:.1f}, mismatched pairs {e_bad:.1f} (0-255)")
assert e_aug < 1.5 * e_raw + 2 and e_aug < 0.5 * e_bad, "augmented flow inconsistent with the images"
again = take(pipe(), 6)
assert all(torch.equal(x["img1"], y["img1"]) and torch.equal(x["flow"], y["flow"]) for x, y in zip(aug, again))
res = take(pipe(), 2, start=4)
assert all(torch.equal(x["img2"], y["img2"]) and torch.equal(x["flow"], y["flow"]) for x, y in zip(res, aug[4:6]))
print("augmented batches deterministic; resume at step 4 identical")
shutil.rmtree(root)
print("ok")
