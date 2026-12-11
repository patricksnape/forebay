"""Several lanes per pipeline: an index_table of frame pairs (img1 = file i, img2 = file i + 1:
frames shared between rows) plus a 16-float vector per row in one shared .bin; .image("img1")
.image("img2").tensor("vec").fields("label") == each column read alone, on classic and window plans.
python bench/spec/check_multilane.py FOLDER SCRATCH"""
import glob
import os
import shutil
import sys

import numpy as np
import torch
import forebay as fb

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
fb.index.table(root, rows, files={"img1": fb.index.File(), "img2": fb.index.File(), "vec": fb.index.File()})


def take(p, k):
    out = []
    for i, (_, b) in enumerate(p):
        out.append({k_: v.clone() if torch.is_tensor(v) else v for k_, v in b.items()})
        if i == k - 1:
            break
    return out


def base():
    return fb.Pipeline(fb.Plan(fb.Dataset(root), global_batch_size=16, seed=3))


SZ = (fb.Resize(110), fb.CenterCrop(96))
multi = take(base().image(column="img1").transform(*SZ, columns=["img1"]).image(column="img2").transform(*SZ, columns=["img2"]).tensor("vec", fb.DType.FLOAT32, (16,))
             .fields("label").to_torch("cuda:0"), 6)
one1 = take(base().image(column="img1").transform(*SZ, columns=["img1"]).to_torch("cuda:0"), 6)
one2 = take(base().image(column="img2").transform(*SZ, columns=["img2"]).to_torch("cuda:0"), 6)
for m, a, b in zip(multi, one1, one2):
    assert torch.equal(m["img1"], a["img1"]) and torch.equal(m["img2"], b["img2"]), "lanes differ from alone"
    r = [int(x) for x in m["row"]]
    assert np.array_equal(m["vec"].float().cpu().numpy(), vec[r]), "vectors differ"
    assert m["label"].tolist() == [rows[x]["label"] for x in r]
print(f"multi-lane: keys {sorted(k for k in multi[0] if torch.is_tensor(multi[0][k]))}; img1 / img2 == alone, "
      f"vec exact, labels; shared frames: img2 of row r is img1 of row r + 1")
# Window plans (reuse + a rule): every lane cuts window blocks by the rows' total bytes over all
# lanes, so they plan identical windows; each lane == that lane alone under the same block sizes.
from dataclasses import replace  # noqa: E402

wplan = dict(global_batch_size=16, seed=3, window=fb.StorageWindow(reuse=2, pool_mb=2, block_mb=1), rule=fb.PerBatch("label", k=4))
mp = (fb.Pipeline(fb.Plan(fb.Dataset(root), **wplan)).image(column="img1").transform(*SZ, columns=["img1"]).image(column="img2").transform(*SZ, columns=["img2"])
      .tensor("vec", fb.DType.FLOAT32, (16,)).fields("label").to_torch("cuda:0"))
wl = mp._multi_window_lens([mp._image, *mp._more_images])
wm = take(mp, 12)
w1 = take(replace(fb.Pipeline(fb.Plan(fb.Dataset(root), **wplan)).image(column="img1").transform(*SZ, columns=["img1"]).to_torch("cuda:0"),
                  _window_lens=wl), 12)
uses = {}
for m, a in zip(wm, w1):
    r = [int(x) for x in m["row"]]
    assert r == [int(x) for x in a["row"]], "window rows differ from the lane alone"
    assert torch.equal(m["img1"], a["img1"]), "window img1 differs"
    assert np.array_equal(m["vec"].float().cpu().numpy(), vec[r]), "window vectors differ"
    lab = [rows[x]["label"] for x in r]
    assert len(set(lab)) <= 4, f"PerBatch(4) violated: {sorted(set(lab))}"
    for x in r:
        uses[x] = uses.get(x, 0) + 1
print(f"window plan (reuse 2, PerBatch 4): 12 steps, lanes in lockstep, img1 == alone, vec exact, "
      f"<= 4 labels per batch, a row used up to {max(uses.values())}x")
shutil.rmtree(root)
print("ok")
