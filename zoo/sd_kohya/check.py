"""SD fine-tuning (kohya sd-scripts): aspect buckets, per-subset repeats, caption ops, flip.
forebay (image buckets with crop=forebay.Crop.COVER, integer weights, forebay.Text ops) vs kohya's BucketManager /
make_buckets / process_caption (ported, reference.py) on COCO val2017 + LVIS tag captions.
python zoo/sd_kohya/check.py DATA_DIR (from prepare.py)"""
import os
import random
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from _harness import Report, frequencies, tv  # noqa: E402

import forebay  # noqa: E402
import forebay_loader as L  # noqa: E402
import reference as K  # noqa: E402
import reference_optimized as O  # noqa: E402
from forebay import text as T  # noqa: E402

uri = sys.argv[1]
r = Report("sd_kohya")
B = 8
attrs = forebay.attributes(forebay.Dataset(uri))
kid = L.kohya_buckets(attrs.values)
native = np.asarray(L.pipeline(uri, B, native_buckets=True)._image_buckets())
r.check("bucket assignment: forebay's native nearest (log aspect) vs kohya (linear)", (native == kid).mean() > 0.98,
        agree=float((native == kid).mean()))
pipe = L.pipeline(uri, B)
r.check("bucket assignment with bucket_of = kohya's", bool((np.asarray(pipe._image_buckets()) == kid).all()))

# Epoch structure.
names = attrs.names["subset"]
reps = np.asarray([L.REPEATS[names[c]] for c in attrs.values["subset"]])
view = pipe.plan.view(steps=int(reps.sum() // B) + 200)
sm = view.samples
rows, steps, ep = sm["row"], sm["step"], sm["epoch"]
homog = all(len(set(kid[rows[steps == s]])) == 1 for s in np.unique(steps))
r.check("every batch is one bucket", homog)
use0 = np.bincount(rows[ep == 0], minlength=len(reps))
# Every image num_repeats times, except each bucket's last partial batch (uses mod B), which kohya
# emits short and forebay carries into the next epoch.
short = {int(b): int((reps - use0)[kid == b].sum()) for b in np.unique(kid)}
rem = {int(b): int(reps[kid == b].sum() % B) for b in np.unique(kid)}
r.check("uses per epoch == num_repeats, but each bucket's last partial batch (uses mod B) carried",
        bool((use0 <= reps).all()) and short == rem, carried=sum(short.values()), expected=sum(rem.values()))
kb = K.epoch_batches(list(kid), list(reps), B, seed=0, epoch=0)
kpartial = sum(len(b) < B for _, b in kb)
f_batches = len(np.unique(steps[ep == 0]))
r.check("batches per epoch: kohya (ceil per bucket, partial last) vs forebay (full, leftovers wait)",
        abs(len(kb) - f_batches) <= len(set(kid)), kohya=len(kb), kohya_partial=kpartial, forebay=f_batches)
kshare = frequencies([b for b, _ in kb], len(L.RESOS))
fshare = frequencies([kid[rows[steps == s][0]] for s in np.unique(steps[ep == 0])], len(L.RESOS))
r.check("batches per bucket share (TV)", tv(kshare, fshare) < 0.05, tv=tv(kshare, fshare))

# Pixels: forebay's cover crop vs kohya's resize (cv2 area / PIL Lanczos) + centre trim.
from PIL import Image  # noqa: E402

it = iter(forebay.Pipeline(forebay.Plan(forebay.Dataset(uri), global_batch_size=B, seed=0, batching=forebay.Buckets(sizes=[(h, w) for w, h in L.RESOS], of=kid.tolist())), forebay.Image()).transform(forebay.Resize(None, fit=forebay.Fit.COVER)).to_torch("cuda:0"))
diffs = []
paths = __import__("forebay.tools._manifest", fromlist=["read_rows"]).read_rows(os.path.join(uri, "_forebay"), None)
src_col = np.asarray(paths["image_object"]) if "image_object" in paths else None
import json  # noqa: E402

import zipfile  # noqa: E402

import pyarrow as pa  # noqa: E402
import pyarrow.ipc as ipc  # noqa: E402

objs = ipc.open_file(pa.py_buffer(zipfile.ZipFile(forebay.Dataset(uri).manifest_path()).read("objects.arrow"))).read_all()
obj_paths = objs.column(objs.column_names[0]).to_pylist()
for k in range(3):
    _, b = next(it)
    for j, row in enumerate(b["row"]):
        path = obj_paths[int(src_col[row])]
        if not os.path.isabs(path):  # (manifest object keys: relative to the dataset, or the root)
            path = os.path.join(uri, path) if os.path.exists(os.path.join(uri, path)) else "/" + path
        img = np.asarray(Image.open(path).convert("RGB"))
        bucket, resized = K.select_bucket(L.RESOS, img.shape[1], img.shape[0])
        ref = K.trim_and_resize(img, bucket, resized).astype(np.float32)
        got = b["image"][j].permute(1, 2, 0).cpu().numpy().astype(np.float32)
        shrink = img.shape[1] >= resized[0] and img.shape[0] >= resized[1]
        diffs.append((shrink, np.abs(got - ref).mean()))
it.close()
dn = [d for s_, d in diffs if s_]
up = [d for s_, d in diffs if not s_]
r.check("pixels vs kohya (shrinking: cv2 INTER_AREA + whole-pixel trim), mean abs uint8 levels", np.mean(dn) < 2.0,
        mean=float(np.mean(dn)), worst=float(max(dn)), images=len(dn))
r.check("pixels vs kohya (enlarging: PIL Lanczos), mean abs uint8 levels (recorded)", True,
        mean=float(np.mean(up)) if up else 0.0, worst=float(max(up)) if up else 0.0, images=len(up))

# Captions: the same caption through kohya's process_caption and forebay's ops, many draws.
cap = "zoo_style, person, dog, frisbee, tree, grass, bench, kite"
n = 40000
random.seed(0)
kc = [K.process_caption(cap) for _ in range(n)]
ops = (forebay.text.CaptionDropout(0.05), forebay.text.TagShuffle(keep=1), forebay.text.TagDropout(0.1, keep=1))
fc = [T.apply(cap, ops, d) for d in range(n)]
tags = [t.strip() for t in cap.split(",")]


def stats(cs):
    empty = np.mean([c == "" for c in cs])
    kept = [c.split(", ") for c in cs if c]
    first_ok = np.mean([k[0] == "zoo_style" for k in kept])
    n_tags = np.asarray([len(k) - 1 for k in kept])
    lead = frequencies([tags.index(k[1]) - 1 for k in kept if len(k) > 1], len(tags) - 1)
    return empty, first_ok, n_tags, lead


ke, kf, kn, kl = stats(kc)
fe, ff, fn, fl = stats(fc)
r.check("caption dropout rate (0.05)", abs(ke - fe) < 0.006, forebay=float(fe), kohya=float(ke))
r.check("keep_tokens: trigger token always first", kf == 1.0 and ff == 1.0)
r.check("tags kept per caption (tag dropout 0.1)", abs(kn.mean() - fn.mean()) < 0.03, forebay=float(fn.mean()),
        kohya=float(kn.mean()))
r.check("shuffle: which tag leads (TV, uniform)", tv(kl, fl) < 0.02, tv=tv(kl, fl))
# The optimized torch loader against kohya's steps, with the same draws.
import random as _random  # noqa: E402

from PIL import Image as _Image  # noqa: E402

from _bench import source_paths  # noqa: E402

_paths, _caps = source_paths(uri), forebay.text.column_strings(forebay.Dataset(uri), "caption")
_ds, _d, _c = O.Images(_paths, _caps, L.RESOS), [], True
for i in range(0, len(_paths), max(1, len(_paths) // 64)):
    img = np.array(_Image.open(_paths[i]).convert("RGB"), np.uint8)
    img = K.trim_and_resize(img, *K.select_bucket(L.RESOS, img.shape[1], img.shape[0]))
    _random.seed(i)
    img = img[:, ::-1] if _random.random() < 0.5 else img
    cap = K.process_caption(_caps[i])
    _random.seed(i)
    got, got_cap = _ds[i]
    _d.append(np.abs(got.numpy()[..., ::-1].astype(np.float32) - img).mean())
    _c &= got_cap == cap
r.check("optimized torch: images == kohya's (mean abs levels), same flips and captions", max(_d) < 1 and _c,
        mean=float(np.mean(_d)), worst=float(max(_d)), images=len(_d))
r.gap("kohya emits each bucket's last partial batch (variable batch size); forebay keeps batches full and "
      "carries leftovers to the next epoch (gap A: budget / variable batches)")
r.gap("forebay's native bucket choice uses log aspect distance (kohya: linear); pass bucket_of for exact")
r.gap("kohya random_crop (random trim offset) not offered by crop=forebay.Crop.COVER (centre only)")
r.gap("kohya enlarges small images with PIL Lanczos; forebay's GPU resize is bilinear (see the enlarging row)")
r.done()
