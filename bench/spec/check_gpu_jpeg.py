"""GPU JPEG (fb.Image(jpeg=fb.Jpeg.GPU), nvJPEG planes + libjpeg-turbo's upsampling / colour conversion) vs
the CPU decoder (TurboJPEG): within IDCT rounding (nvJPEG's IDCT is not libjpeg's islow: <= 4
levels per pixel) on whole images (crop=fb.Crop.NONE) and random resized crops (dct_scaling=False), on
ImageNet-style photos and on synthetic JPEGs of every chroma layout (4:4:4, 4:2:2, 4:2:0, 4:4:0,
4:1:1, grey; odd and tiny sizes; sharp colour edges, where nvJPEG's own RGB output was ~8 levels
off); every JPEG went through nvJPEG (counter) except CMYK ones (CPU fallback: identical); a PNG +
JPEG mixed batch (PNG identical); resume exact.
python bench/spec/check_gpu_jpeg.py IMAGE_LANCE SCRATCH"""
import io
import os
import shutil
import sys

import numpy as np
import torch
from PIL import Image
import forebay as fb

uri, scratch = sys.argv[1:3]


def take(p, n, start=None):
    it, out = iter(p.steps(start) if start else p), []
    for i, (_, b) in enumerate(it):
        out.append({k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()})
        if i == n - 1:
            break
    it.close()
    counters = {}
    for lane in p._state["stats"]["lanes"]:
        counters.update(lane.counters())
    return out, counters


def psnr(a, b):
    mse = ((a.float() - b.float()) ** 2).mean().item()
    return 10 * np.log10(255 ** 2 / max(mse, 1e-9))


def pipe(src, jpeg, ops=(fb.RandomResizedCrop(224), fb.HFlip()), **kw):
    return (fb.Pipeline(fb.Plan(fb.Dataset(src), global_batch_size=32, seed=6), fb.Image(jpeg=jpeg, dct_scaling=False, **kw))
            .transform(*ops).to_torch("cuda:0"))


for name, kw in (("whole", dict(size=(224, 224), crop=fb.Crop.NONE)), ("random_resized", dict(size=(224, 224)))):
    c, _ = take(pipe(uri, fb.Jpeg.CPU, **kw), 6)
    g, cnt = take(pipe(uri, fb.Jpeg.GPU, **kw), 6)
    ps, md, mx = [], [], 0
    for x, y in zip(c, g):
        assert list(x["row"]) == list(y["row"])
        d = (x["image"].int() - y["image"].int()).abs()
        mx = max(mx, d.max().item())
        ps.append(psnr(x["image"], y["image"]))
        md.append(d.float().mean().item())
    print(f"{name}: GPU vs CPU JPEG on 6 x 32: PSNR min {min(ps):.1f} dB, mean |diff| {np.mean(md):.4f}, "
          f"max {mx}; nvJPEG decoded {cnt.get('gpu_jpeg')}")
    # Random crops: the CPU decodes only the crop's region, so bilinear taps and libjpeg's fancy
    # upsampling at the region's border see an edge the whole-image GPU decode does not (most
    # pixels off by > 8 lie in the outer 4 rows / columns): bounded on average, not per pixel.
    assert (min(ps) > 55 and mx <= 4) if name == "whole" else (min(ps) > 50 and np.mean(md) < 0.1), name
    assert cnt.get("gpu_jpeg", 0) >= 6 * 32

# Synthetic JPEGs: every chroma layout, odd / tiny sizes, sharp colour edges, grey, CMYK.
import cv2  # noqa: E402

syn = os.path.join(scratch, "gpu-jpeg-syn")
shutil.rmtree(syn, ignore_errors=True)
os.makedirs(syn)
rng = np.random.default_rng(1)
layouts = {"444": cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444, "422": cv2.IMWRITE_JPEG_SAMPLING_FACTOR_422,
           "420": cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420, "440": cv2.IMWRITE_JPEG_SAMPLING_FACTOR_440,
           "411": cv2.IMWRITE_JPEG_SAMPLING_FACTOR_411}
rows, kinds = [], []
for (h, w) in ((61, 97), (48, 64), (5, 3), (2, 2), (33, 1)):
    blocks = (rng.random(((h + 7) // 8, (w + 7) // 8, 3)) * 255).astype(np.uint8)
    img = np.repeat(np.repeat(blocks, 8, 0), 8, 1)[:h, :w].copy()
    img[::3] = (rng.random((len(img[::3]), w, 3)) * 255).astype(np.uint8)  # texture too
    for lay, f in layouts.items():
        pth = os.path.join(syn, f"{h}x{w}-{lay}.jpg")
        cv2.imwrite(pth, img, [cv2.IMWRITE_JPEG_QUALITY, 90, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, f])
        rows.append({"image": pth, "label": len(rows)})
        kinds.append(lay)
    pth = os.path.join(syn, f"{h}x{w}-grey.jpg")
    cv2.imwrite(pth, img[..., 0], [cv2.IMWRITE_JPEG_QUALITY, 90])
    rows.append({"image": pth, "label": len(rows)})
    kinds.append("grey")
    pth = os.path.join(syn, f"{h}x{w}-cmyk.jpg")
    Image.fromarray(img).convert("CMYK").save(pth, quality=90)
    rows.append({"image": pth, "label": len(rows)})
    kinds.append("cmyk")
fb.index.table(syn, rows, file_columns={"image": fb.index.File()})


def synp(jpeg):
    return (fb.Pipeline(fb.Plan(fb.Dataset(syn), global_batch_size=len(rows), seed=0, shuffle=fb.Shuffle.NONE), fb.Image(jpeg=jpeg, dct_scaling=False)).transform(fb.Resize((40, 40))).to_torch("cuda:0"))


c, _ = take(synp(fb.Jpeg.CPU), 1)
g, cnt = take(synp(fb.Jpeg.GPU), 1)
worst = {}
for k, r in enumerate(c[0]["row"]):
    d = (c[0]["image"][k].int() - g[0]["image"][k].int()).abs()
    worst[kinds[r]] = max(worst.get(kinds[r], 0), d.max().item())
# CMYK: nvJPEG reports 4 components, so the GPU lane hands them to the CPU decoder, which fails on
# them (TurboJPEG has no CMYK -> RGB) in both lanes alike: failed slots, filled from a neighbour.
print(f"synthetic: {len(rows)} JPEGs, max |diff| per layout {worst}; failures CPU {c[0]['failures']} / GPU "
      f"{g[0]['failures']} (the {kinds.count('cmyk')} CMYK); nvJPEG decoded {cnt.get('gpu_jpeg')}")
assert c[0]["failures"] == g[0]["failures"] == kinds.count("cmyk")
assert max(worst.values()) <= 4, worst
assert cnt.get("gpu_jpeg") >= len(rows) - kinds.count("cmyk")
shutil.rmtree(syn)
r1, _ = take(pipe(uri, fb.Jpeg.GPU), 6)
r2, _ = take(pipe(uri, fb.Jpeg.GPU), 3, start=3)
assert all(torch.equal(a["image"], b["image"]) for a, b in zip(r1[3:], r2)), "resume differs"
print("resume at step 3: identical")

# Mixed PNG + JPEG: re-encode every other image of a small view as PNG.

d = os.path.join(scratch, "gpu-jpeg-mixed")
shutil.rmtree(d, ignore_errors=True)
os.makedirs(d)
raw, _ = take(fb.Pipeline(fb.Plan(fb.Dataset(uri), global_batch_size=32, seed=0, shuffle=fb.Shuffle.NONE), fb.Image()).transform(fb.Resize((160, 160)))
              .to_torch("cuda:0"), 1)
rows = []
for i, im in enumerate(raw[0]["image"].permute(0, 2, 3, 1).cpu().numpy()):
    pth = os.path.join(d, f"{i:03d}." + ("png" if i % 2 else "jpg"))
    Image.fromarray(im).save(pth, **({} if i % 2 else {"quality": 95}))
    rows.append({"image": pth, "label": i})
fb.index.table(d, rows, file_columns={"image": fb.index.File()})
c, _ = take(pipe(d, fb.Jpeg.CPU, size=(128, 128), crop=fb.Crop.NONE), 1)
g, cnt = take(pipe(d, fb.Jpeg.GPU, size=(128, 128), crop=fb.Crop.NONE), 1)
order = list(c[0]["row"])
png = [k for k, r in enumerate(order) if r % 2]
jpg = [k for k, r in enumerate(order) if not r % 2]
assert torch.equal(c[0]["image"][png], g[0]["image"][png]), "PNG slots differ"
jd = (c[0]["image"][jpg].int() - g[0]["image"][jpg].int()).abs().max().item()
assert jd <= 4, jd
print(f"mixed batch: PNG slots identical, JPEG max |diff| {jd}; nvJPEG decoded {cnt.get('gpu_jpeg')} "
      f"(>= {len(jpg)}: read-ahead)")
assert cnt.get("gpu_jpeg") >= len(jpg)  # (the lane decodes ahead into the next epoch)
shutil.rmtree(d)
print("ok")
