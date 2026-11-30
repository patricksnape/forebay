"""fb.prime_for on SPDL's image_dataloading pipeline (letterbox into 224 x 224, storage order): the
prime stores each image at the lane's fitted size, so the lane on the primed dataset copies pixels 1:1 (its
output == the stored image centred on black, exactly), and matches the unbaked pipeline up to the
resize filter (PSNR). python bench/spec/check_prime_for.py IMAGENET_LANCE SCRATCH MANIFEST_BIN [N]"""
import os
import shutil
import sys

import numpy as np
import torch
import forebay as fb

src, scratch, mbin = sys.argv[1:4]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 512
out = os.path.join(scratch, "bakefor-in")
shutil.rmtree(out, ignore_errors=True)
pipe = (fb.Pipeline(fb.Plan(fb.Dataset(src), batch=32, shuffle=fb.Shuffle.NONE))
        .image(224, crop=fb.Crop.NONE, letterbox=True).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=8))))
specs, lane, notes = fb.plan_prime(pipe)
print("plan:", notes, lane)
rep = fb.prime_for(pipe, out, rows=range(N), manifest_bin=mbin, tmpdir=scratch, verify=16)
print(rep.text())
assert all(v["ok"] for v in rep.verify.values()), rep.verify
pb = rep.pipeline
from dataclasses import replace  # noqa: E402


def take(p, n):
    got = []
    for _, b in p:
        got.append({k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()})
        if sum(len(x["row"]) for x in got) >= n:
            break
    return got


a = take(pipe, N)
b = take(pb, N)
codec = specs["image"].codec
ps, exact = [], 0
for x, y in zip(a, b):
    for j in range(len(x["row"])):
        u, v = x["image"][j].float(), y["image"][j].float()
        ps.append(10 * np.log10(255 ** 2 / max((u - v).pow(2).mean().item(), 1e-9)))
# 1:1 copy: the primed lane's output == the stored pixels centred on a black 224 x 224 canvas.
from forebay import decode_blob  # noqa: E402
from forebay.tools.union import _read_manifest  # noqa: E402

rows, objs, meta = _read_manifest(out)
for k in range(8):
    o, off, ln = (rows.column(f"image.{c}")[k].as_py() for c in ("object", "offset", "len"))
    with open("/" + objs[o].lstrip("/"), "rb") as f:
        f.seek(off)
        blob = f.read(ln)
    if codec is fb.Codec.FBZC:
        h0 = int(b[0]["image"].shape[2])
        img = np.frombuffer(decode_blob(blob), np.uint8)
        # stored size from the lane's fitted geometry: find (h, w) with h * w * 3 == size and h or w == 224
        n = img.size // 3
        hw = [(224, n // 224)] if n % 224 == 0 and n // 224 <= 224 else []
        hw += [(n // 224, 224)] if n % 224 == 0 and n // 224 <= 224 else []
        ok = False
        for h, w in hw:
            im = img.reshape(h, w, 3)
            canvas = np.zeros((224, 224, 3), np.uint8)
            y0, x0 = (224 - h) // 2, (224 - w) // 2
            canvas[y0:y0 + h, x0:x0 + w] = im
            got = b[k // 32]["image"][k % 32].permute(1, 2, 0).cpu().numpy()
            ok |= np.array_equal(got, canvas)
        exact += ok
# Not equal by design: the unbaked lane decodes JPEGs DCT-scaled (dct_scaling, lossy) then resizes on
# the GPU; the primed dataset decodes full size and area-resizes. Fine textures shrunk a lot differ most.
print(f"primed lane vs unbaked lane: PSNR mean {np.mean(ps):.1f} dB, min {np.min(ps):.1f} (decode / resize filters differ)")
print(f"1:1 copies: {exact}/8 primed images reproduced exactly by the lane")
assert np.mean(ps) > 30 and np.min(ps) > 20 and (codec is not fb.Codec.FBZC or exact == 8)
shutil.rmtree(out)
print("ok")
