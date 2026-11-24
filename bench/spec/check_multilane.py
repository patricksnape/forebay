"""Several lanes per pipeline: an index_table of frame pairs (img1 = file i, img2 = file i + 1:
frames shared between rows) plus a 16-float vector per row in one shared .bin; .image("img1")
.image("img2").tensor("vec").fields("label") == each column read alone; window plans refused.
python bench/spec/check_multilane.py FOLDER SCRATCH"""
import glob
import os
import shutil
import sys

import numpy as np
import torch
import forebay as fb
from forebay.tools.index_files import File, index_table

folder, scratch = sys.argv[1:3]
root = os.path.join(scratch, "pairs")
shutil.rmtree(root, ignore_errors=True)
os.makedirs(root)
files = sorted(glob.glob(f"{folder}/000[0-3]/*.jpg"))[:401]
n = len(files) - 1
vec = np.random.default_rng(0).standard_normal((n, 16)).astype(np.float32)
vec.tofile(os.path.join(root, "vec.bin"))
rows = [{"img1": files[i], "img2": files[i + 1], "vec": (os.path.join(root, "vec.bin"), i * 64, 64),
         "label": int(files[i].rsplit("/", 2)[-2])} for i in range(n)]
index_table(root, rows, files={"img1": File(), "img2": File(), "vec": File()})


def take(p, k):
    out = []
    for i, (_, b) in enumerate(p):
        out.append({k_: v.clone() if torch.is_tensor(v) else v for k_, v in b.items()})
        if i == k - 1:
            break
    return out


def base():
    return fb.Pipeline(fb.Plan(fb.Dataset(root), batch=16, seed=3))


img = dict(size=96, crop="center", crop_resize=110)
multi = take(base().image(column="img1", **img).image(column="img2", **img).tensor("vec", "float32", (16,))
             .fields("label").to_torch("cuda:0"), 6)
one1 = take(base().image(column="img1", **img).to_torch("cuda:0"), 6)
one2 = take(base().image(column="img2", **img).to_torch("cuda:0"), 6)
for m, a, b in zip(multi, one1, one2):
    assert torch.equal(m["img1"], a["img1"]) and torch.equal(m["img2"], b["img2"]), "lanes differ from alone"
    r = [int(x) for x in m["row"]]
    assert np.array_equal(m["vec"].float().cpu().numpy(), vec[r]), "vectors differ"
    assert m["label"].tolist() == [rows[x]["label"] for x in r]
print(f"multi-lane: keys {sorted(k for k in multi[0] if torch.is_tensor(multi[0][k]))}; img1 / img2 == alone, "
      f"vec exact, labels; shared frames: img2 of row r is img1 of row r + 1")
try:
    take(fb.Pipeline(fb.Plan(fb.Dataset(root), batch=16, window=fb.Window())).image(column="img1")
         .image(column="img2").to_torch("cuda:0"), 1)
    raise AssertionError("window plan accepted")
except ValueError as e:
    print("window plan refused:", str(e)[:80])
shutil.rmtree(root)
print("ok")
