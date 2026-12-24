"""Codec Avatars (AVA-256): forebay on the capture as-is vs the official SingleCaptureDataset, per
(frame, camera): camera image and average texture (AVIF: forebay libdav1d + YUV -> RGB vs
pillow-avif / libavif), mesh vertices, head pose, camera rotation / position in head coordinates,
focal / principal point; every (frame, camera) once per epoch.
python zoo/ava256/check.py CAPTURE_DECODER_DIR INDEX_DIR (from prepare.py)"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from _harness import Report  # noqa: E402

import forebay_loader as L  # noqa: E402
import reference as R  # noqa: E402
import reference_optimized as O  # noqa: E402

cap, uri = sys.argv[1:3]
r = Report("ava256")
cams = sorted(f[3:-4] for f in os.listdir(os.path.join(cap, "image")) if f.endswith(".zip"))
ref = R.dataset(cap, cams)
pipe = L.pipeline(uri, cap, cams, batch=16)
n = pipe.plan.attributes().rows
v = pipe.plan.view(steps=-(-n // 16))
r.check("every (frame, camera) once per epoch", len(np.unique(v.samples["row"][v.samples["epoch"] == 0])) == n, samples=n)
it = pipe.to_torch("cuda:0").steps()
img_d, img_off, tex_d, vert_ok, geo_ok, k_ok = [], [], [], True, True, True
for k, (_, b) in enumerate(it):
    for j in range(len(b["row"])):
        fr, ci = int(b["frame"][j].item()), int(b["camera"][j].item())
        o = ref.official.fetch_data_from_disk(str(fr), cams[ci])
        d = np.abs(b["image"][j].cpu().numpy() - o["image"])
        img_d.append(d.mean())
        img_off.append((d > 1.01).mean())
        tex_d.append(np.abs(b["avgtex"][j].cpu().numpy() - o["avgtex"]).max() * ref.official.texstd)
        vert_ok &= np.allclose(b["verts"][j].cpu().numpy(), o["verts"], atol=1e-5)
        geo_ok &= (np.allclose(b["headpose"][j].cpu().numpy(), o["headpose"], atol=1e-5)
                   and np.allclose(b["camrot"][j].cpu().numpy(), o["camrot"], atol=1e-4)
                   and np.allclose(b["campos"][j].cpu().numpy(), o["campos"], rtol=1e-5, atol=1e-3))
        k_ok &= np.allclose(b["focal"][j].cpu().numpy(), o["focal"]) and np.allclose(b["princpt"][j].cpu().numpy(), o["princpt"])
    if k == 7:
        break
it.close()
r.check("camera image (AVIF) vs the official loader (pillow-avif), mean abs levels", np.mean(img_d) < 0.2,
        mean=float(np.mean(img_d)), share_off_by_more_than_1=float(np.mean(img_off)), samples=len(img_d))
r.check("average texture (AVIF) vs official, max abs levels", max(tex_d) <= 5, worst=float(max(tex_d)))
r.check("mesh vertices (normalised) == official", bool(vert_ok))
r.check("head pose, camera rotation / position in head coordinates == official", bool(geo_ok))
r.check("focal / principal point at the downsample == official", bool(k_ok))
# The optimized torch loader against the official per-sample loader.
b = next(O.loader(ref, cap, 16, 2, 1))
worst = dict.fromkeys(("image", "avgtex", "verts", "headpose", "camrot", "campos", "focal", "princpt"), 0.0)
for j in range(len(b["frame"])):
    o = ref.official.fetch_data_from_disk(str(int(b["frame"][j])), cams[int(b["camera"][j])])
    for k in worst:
        worst[k] = max(worst[k], float(np.abs(b[k][j].cpu().numpy() - o[k]).max()))
r.check("optimized torch: every array == the official loader's", worst.pop("campos") < 1e-3 and max(worst.values()) < 1e-4,
        **worst)
r.gap("AVIF decodes on the CPU (libdav1d); an NVDEC with AV1 could decode it on the GPU")
r.gap("YUV -> RGB in float vs libyuv's fixed point: within 1 level on all but ~0.01% of pixels (<= 4)")
r.done()
