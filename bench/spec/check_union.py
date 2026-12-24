"""Dataset unions (sample_from_datasets): ImageNet val + Imagenette as one manifest; where= one of
them == that dataset alone (pixels, labels); Mixture over `dataset` gives the asked shares; the lane
reads mixed batches. python bench/spec/check_union.py IN_LANCE NETTE_LANCE SCRATCH"""
import os
import shutil
import sys

import numpy as np
import torch
import forebay as fb
from forebay.index import union

a, b, scratch = sys.argv[1:4]
out = os.path.join(scratch, "mix")
shutil.rmtree(out, ignore_errors=True)
os.makedirs(out)
union(out, [fb.Dataset(a), fb.Dataset(b)], names=["in", "nette"])
attrs = fb.attributes(fb.Dataset(out))
print("union rows", attrs.rows, "dataset names", attrs.names.get("dataset"))


def take(p, n):
    out_ = []
    for i, (_, x) in enumerate(p.steps()):
        out_.append({k: v.clone() if torch.is_tensor(v) else v for k, v in x.items()})
        if i == n - 1:
            break
    return out_


def imgs(uri, **plan):
    return take(fb.Pipeline(fb.Plan(fb.Dataset(uri), global_batch_size=32, shuffle=fb.Shuffle.NONE, **plan), fb.Image(), fb.Fields("label")).transform(fb.Resize(110), fb.CenterCrop(96)).to_torch("cuda:0"), 6)


ref, got = imgs(b), imgs(out, where="dataset == 'nette'")
assert all(torch.equal(x["image"], y["image"]) and torch.equal(x["label"], y["label"]) for x, y in zip(ref, got))
print("where dataset == 'nette': == Imagenette alone (pixels, labels)")
p = (fb.Pipeline(fb.Plan(fb.Dataset(out), global_batch_size=64, weights=fb.Mixture("dataset", proportion={"in": 0.25, "nette": 0.75})), fb.Image(), fb.Fields("label")).transform(fb.RandomResizedCrop(96), fb.HFlip()).to_torch("cuda:0"))
v = p.plan.view(steps=60, columns=("dataset",))
share = np.mean(v.samples["dataset"] == attrs.names["dataset"].index("nette"))
print(f"Mixture 25/75: nette share {share:.3f} over {len(v.samples['dataset'])} samples")
assert abs(share - 0.75) < 0.03
mixed = take(p, 5)
nd = [len(set(np.asarray(attrs['dataset'])[list(x['row'])].tolist())) for x in mixed]
assert max(nd) == 2, nd
print("lane reads both datasets in mixed batches", nd)
shutil.rmtree(out)
print("ok")
