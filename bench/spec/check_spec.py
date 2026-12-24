"""The sampling spec end to end on ImageNet val: annotations (paths, a CSV, derived), where /
weights / rules over them, Plan.view columns, delivered fields. python bench/spec/check_spec.py URI"""
import os
import shutil
import sys
import tempfile

import numpy as np
import forebay as fb

uri = sys.argv[1]
ds = fb.Dataset(uri)
shutil.rmtree(os.path.join(uri, "_forebay", "annotations"), ignore_errors=True)

# 1. Annotate: class directory from the path, a CSV with split + quality, a derived superclass.
keys = fb.annotations.row_keys(ds)[1]
rng = np.random.default_rng(0)
tmp = tempfile.mkdtemp()
csv = os.path.join(tmp, "meta.csv")
with open(csv, "w") as f:
    f.write("path,split,quality\n")
    for k in keys:
        f.write(f"{k},{'train' if rng.random() < 0.9 else 'heldout'},{rng.random():.4f}\n")
ann = fb.annotations.annotate(ds, "meta")
ann.from_paths(r"/folder/(?P<wnid>\d{4})/")
ann.from_table(csv, on="path", columns={"split": fb.annotations.Category(), "quality": fb.annotations.Numeric()})
ann.derive("superclass", lambda a: a["label"] // 50)
print("committed", ann.commit())
attrs = fb.attributes(ds)
print("attributes:", {k: attrs.kinds[k] for k in attrs.keys()})
assert (attrs["wnid"] >= 0).all() and len(attrs.names["superclass"]) == 20

# 2. where + Balance + PerBatch over the annotations.
plan = fb.Plan(ds, global_batch_size=64, where="split == 'train' and quality > 0.2",
               weights=fb.Balance("superclass"), rule=fb.PerBatch("superclass", k=4))
pipe = fb.Pipeline(plan, fb.Image(), fb.Fields("superclass", "quality")).transform(fb.RandomResizedCrop(224), fb.HFlip()).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=8)))
view = pipe.plan.view(steps=300, columns=("superclass", "quality", "split"))
sm = view.samples
train = attrs.names["split"].index("train")
assert (sm["split"] == train).all() and (sm["quality"] > 0.2).all(), "where violated"
share = np.bincount(sm["superclass"], minlength=20) / len(sm["superclass"])
wf = view.steps["well_formed"].mean()
print(f"where holds for all {len(sm['row'])} planned samples; superclass shares {share.min():.3f}-{share.max():.3f} "
      f"(balanced = 0.050); PerBatch(superclass, 4) well-formed {100 * wf:.1f}%")
print(view.sql("SELECT superclass, COUNT(*) AS n FROM samples GROUP BY superclass ORDER BY n DESC LIMIT 3"))

# 3. Delivered batches match the plan and carry the fields.
rows, sup = [], []
for i, (_, b) in enumerate(pipe.steps()):
    rows += b["row"].tolist()
    sup += b["superclass"].cpu().tolist()
    assert b["quality"].dtype.is_floating_point
    if i == 19:
        break
assert rows == sm["row"][:len(rows)].tolist(), "delivered rows differ from the plan"
assert sup == sm["superclass"][:len(sup)].tolist(), "fields differ"
print(f"delivered {len(rows)} rows match the plan; fields superclass/quality delivered")

# 4. Mixture semantics: proportion and repeat.
for name, w, check in [
    ("Mixture(split, proportion heldout 50%)", fb.Mixture("split", proportion={"heldout": 0.5}),
     lambda v: (v.samples["split"] != train).mean()),
    ("Mixture(split, repeat heldout x3)", fb.Mixture("split", repeat={"heldout": 3}),
     lambda v: (v.samples["split"] != train).mean()),
]:
    p = fb.Pipeline(fb.Plan(ds, global_batch_size=64, weights=w), fb.Image()).transform(fb.RandomResizedCrop(224), fb.HFlip())
    v = p.plan.view(steps=700, columns=("split",))
    print(f"{name}: heldout share {check(v):.3f}; epoch rows {v.epoch_samples}")

# 5. RepeatFactor over a rare-class tag set.
ann = fb.annotations.annotate(ds, "tags")
rare = rng.random(len(keys)) < 0.01
ann.from_table({"path": keys, "objects": [("rare,common" if r else "common") for r in rare]}, on="path",
               columns={"objects": fb.annotations.Tags()})
ann.commit()
p = fb.Pipeline(fb.Plan(ds, global_batch_size=64, weights=fb.RepeatFactor("objects", thresh=0.1)), fb.Image()).transform(fb.RandomResizedCrop(224), fb.HFlip())
v = p.plan.view(steps=200)
print(f"RepeatFactor(objects, 0.1): rare-tag rows {100 * rare[v.samples['row']].mean():.1f}% of samples (stored: {100 * rare.mean():.1f}%)")
