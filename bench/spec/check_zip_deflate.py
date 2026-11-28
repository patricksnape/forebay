"""Deflated zip members, inflated on read: the same samples (PNG images, a 1.2 MB float32 tensor,
a .cls label) in a stored zip and a deflated zip, indexed with index_shards: image batches equal,
tensors == numpy (the tensor lane reads the member in 1 MiB chunks: the inflate cache), labels
equal, python-stage bytes == the members. python bench/spec/check_zip_deflate.py SCRATCH"""
import os
import shutil
import sys
import zipfile

import cv2
import numpy as np
import torch
import forebay as fb
from forebay.tools.index_shards import index

scratch = sys.argv[1]
rng = np.random.default_rng(0)
N = 24
imgs = [(rng.random((96, 128, 3)) * 255).astype(np.uint8) for _ in range(N)]
for im in imgs:  # compressible structure
    im[::4] = 255
vecs = [np.repeat(rng.standard_normal(1000).astype(np.float32), 300) for _ in range(N)]  # 1.2 MB each
dirs = {}
for mode, method in (("stored", zipfile.ZIP_STORED), ("deflated", zipfile.ZIP_DEFLATED)):
    d = os.path.join(scratch, f"zip-{mode}")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    with zipfile.ZipFile(os.path.join(d, "shard.zip"), "w", compression=method) as z:
        for i in range(N):
            z.writestr(f"s/k{i:03d}.png", cv2.imencode(".png", imgs[i][..., ::-1])[1].tobytes())
            z.writestr(f"s/k{i:03d}.bin", vecs[i].tobytes())
            z.writestr(f"s/k{i:03d}.cls", str(i % 5))
    index(d, pattern="*.zip")
    dirs[mode] = d
    print(mode, "zip:", os.path.getsize(os.path.join(d, "shard.zip")) // 1024, "KiB")


def batches(d, n=3):
    p = (fb.Pipeline(fb.Plan(fb.Dataset(d), batch=8, seed=0, shuffle=fb.Shuffle.NONE))
         .image(column="image", size=(96, 128), crop=fb.Crop.NONE, dct_scaling=False)
         .tensor("bin", fb.DType.FLOAT32, (300000,)).fields("label").to_torch("cuda:0"))
    out, it = [], iter(p)
    for i, (_, b) in enumerate(it):
        out.append({k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()})
        if i == n - 1:
            break
    it.close()
    return out


a, b = batches(dirs["stored"]), batches(dirs["deflated"])
for x, y in zip(a, b):
    assert torch.equal(x["image"], y["image"]), "images differ"
    r = [int(v) for v in y["row"]]
    assert np.array_equal(y["bin"].cpu().numpy(), np.stack([vecs[i] for i in r])), "tensors differ"
    assert y["label"].cpu().tolist() == [i % 5 for i in r] == x["label"].cpu().tolist(), "labels differ"
    assert np.array_equal(y["image"][0].permute(1, 2, 0).cpu().numpy(), imgs[r[0]]), "PNG pixels differ"
print("lanes: deflated == stored (images, 1.2 MB tensors in chunks, labels), PNG pixels exact")
src = fb._forebay.RowSource(dirs["deflated"], 1, ["image", "bin"])
got = src.read([3, 17], copy=True)
assert bytes(got[1][1]) == vecs[17].tobytes(), "python stage bytes differ"
assert cv2.imdecode(np.frombuffer(bytes(got[0][0]), np.uint8), cv2.IMREAD_COLOR)[..., ::-1].tolist() == imgs[3].tolist()
print("python stage: inflated member bytes == the originals")
for d in dirs.values():
    shutil.rmtree(d)
print("ok")
