"""Prime: the Sintel view (index_table pairs: frames shared between pairs, flow shared by clean /
final) into Lance with every unique blob once; batches of the primed dataset == the view's
(storage order); grouped by scene with PNG -> FBZC: the same pixels (lossless) read as FBZC.
python bench/spec/check_bake.py SINTEL_TRAINING SCRATCH MANIFEST_BIN"""
import glob
from forebay.tools._manifest import read_rows as _read_rows
import os
import shutil
import sys

import numpy as np
import torch
import forebay as fb

train, scratch, mbin = sys.argv[1:4]
src = os.path.join(scratch, "sintel-view")
shutil.rmtree(src, ignore_errors=True)
os.makedirs(src)
rows = []
for pas in ("clean", "final"):
    for scene in sorted(os.listdir(os.path.join(train, pas)))[:6]:
        fr = sorted(glob.glob(os.path.join(train, pas, scene, "*.png")))
        for i in range(len(fr) - 1):
            rows.append({"img1": fr[i], "img2": fr[i + 1], "pass": pas, "scene": scene,
                         "flow": os.path.join(train, "flow", scene, os.path.basename(fr[i])[:-4] + ".flo")})
fb.index.table(src, rows, files={"img1": fb.index.File(), "img2": fb.index.File(),
                              "flow": fb.index.File(offset=12, kind=fb.Kind(fb.Codec.RAW, fb.Role.VECTOR_FIELD, fb.DType.FLOAT32, (436, 1024, 2)))})
print(fb.prime(src, os.path.join(scratch, "unused"), dry_run=True).text())


def take(uri, fmt=fb.ImageFormat.AUTO, n=4, **plan):
    p = (fb.Pipeline(fb.Plan(fb.Dataset(uri), batch=4, seed=0, **plan))
         .image(column="img1", size=(436, 1024), crop=fb.Crop.NONE, dct_scaling=False, format=fmt)
         .image(column="img2", size=(436, 1024), crop=fb.Crop.NONE, dct_scaling=False, format=fmt)
         .tensor("flow", fb.DType.FLOAT32, (436, 1024, 2)).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=8), image=fb.tuning.Image(staging_mb=96))))
    out = []
    for i, (_, b) in enumerate(p):
        out.append({k: v.clone() if torch.is_tensor(v) else v for k, v in b.items()})
        if i == n - 1:
            break
    return out


out1 = os.path.join(scratch, "sintel-baked")
rep = fb.prime(src, out1, manifest_bin=mbin)
print(rep.text())
a, b = take(src), take(out1)
assert all(torch.equal(x[k], y[k]) for x, y in zip(a, b) for k in ("img1", "img2", "flow")), "primed != view"
print("storage-order prime: batches == the view (img1, img2, flow)")
out2 = os.path.join(scratch, "sintel-baked-fbzc")
rep2 = fb.prime(src, out2, order="scene", transcode={"img1": "fbzc", "img2": "fbzc"}, manifest_bin=mbin)
print(rep2.text())
ks = fb.kinds(out2)
assert ks["img1"].codec is fb.Codec.FBZC and ks["flow"].role is fb.Role.VECTOR_FIELD
attrs = fb.attributes(fb.Dataset(out2))
names = attrs.names["scene"]
sc = [names[i] for i in attrs["scene"]]
assert sc == sorted(sc), "not grouped by scene"
# Same rows: look the view's rows up by key (`source` = img1 path) in the primed order.
import pyarrow.ipc as ipc  # noqa: E402

key_b = _read_rows(os.path.join(out2, "_forebay")).column("source").to_pylist()
key_s = _read_rows(os.path.join(src, "_forebay")).column("source").to_pylist()
where = {k: i for i, k in enumerate(key_b)}
fz = take(out2, fmt=fb.ImageFormat.FBZC, n=4, shuffle=fb.Shuffle.NONE)
va = take(src, n=60, shuffle=fb.Shuffle.NONE)
by_src = {r: (x["img1"][j], x["flow"][j]) for x in va for j, r in enumerate(x["row"])}
checked = 0
for x in fz:
    for j, r in enumerate(x["row"]):
        s = key_s.index(key_b[r])
        if s in by_src:
            assert torch.equal(x["img1"][j], by_src[s][0]) and torch.equal(x["flow"][j], by_src[s][1])
            checked += 1
assert checked > 0
print(f"scene-grouped FBZC prime: {checked} samples == the view's (lossless), kinds {ks['img1'].codec}")
# Plan order: rows in the order a pipeline's epoch 0 first reads them.
pp = fb.Pipeline(fb.Plan(fb.Dataset(src), batch=4, seed=5)).image(column="img1", size=(436, 1024), crop=fb.Crop.NONE)
out3 = os.path.join(scratch, "sintel-baked-plan")
fb.prime(src, out3, order=pp, columns=["img1"], manifest_bin=mbin)
first = []
for r in pp.plan_view(steps=10).samples["row"].tolist():
    if r not in first:
        first.append(r)
key_p = _read_rows(os.path.join(out3, "_forebay")).column("source").to_pylist()
assert key_p[:len(first)] == [key_s[r] for r in first], "plan-order prime order"
print("plan-order prime: rows in the plan's first-use order")
for d in (src, out1, out2, out3):
    shutil.rmtree(d, ignore_errors=True)
print("ok")
