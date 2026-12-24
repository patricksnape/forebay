"""LVIS detection sampling: detectron2 RepeatFactorTrainingSampler + AspectRatioGroupedDataset vs
forebay RepeatFactor("cats") + Homogeneous("orient"). Compares repeat factors (exact), expected
uses per image (forebay's plan vs r), the share of samples by LVIS frequency class (rare / common /
frequent) and per category, orientation homogeneity, and engine == plan.view().
python zoo/detection_lvis/check.py LVIS_INDEX [LVIS_V1_VAL_JSON] DATASET (from prepare.py)"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Report, expected_tv, frequencies, tv  # noqa: E402

import forebay  # noqa: E402
from forebay.spec import RepeatFactor  # noqa: E402
import forebay_loader  # noqa: E402
import reference  # noqa: E402

uri = sys.argv[1]
B, EPOCHS = 16, 4
meta = json.load(open(os.path.join(uri, "lvis_meta.json")))
cats = meta["cats"]
freq = {int(k): v for k, v in meta["freq"].items()}
pipe = forebay_loader.pipeline(uri, B)
attrs = pipe.plan.attributes()
land = np.asarray([attrs.names["orient"][c] == "landscape" for c in attrs["orient"]]) if hasattr(attrs, "names") \
    else None
r = Report("detection_lvis")
ref, rf = reference.batches(cats, land, B, EPOCHS)
fb_rf = RepeatFactor("cats", thresh=0.001).factors(attrs, np.ones(attrs.rows, bool))
r.check("repeat factors == detectron2's", np.allclose(fb_rf, rf), max_abs=float(np.abs(fb_rf - rf).max()),
        mean=float(rf.mean()))
steps = pipe.plan.epoch_bounds(EPOCHS - 1)[1]  # the first EPOCHS epochs, exactly
v = pipe.plan.view(steps=int(steps))
rows = v.samples["row"]
uses = np.bincount(rows, minlength=len(cats)) / EPOCHS
ref_uses = np.bincount(np.concatenate(ref), minlength=len(cats)) / EPOCHS
corr, corr_ref = float(np.corrcoef(uses, rf)[0, 1]), float(np.corrcoef(ref_uses, rf)[0, 1])
# Both round fractional repeats per epoch, so over a few epochs uses track r with the same noise.
r.check("uses per image track r as detectron2's do", corr >= corr_ref - 0.03 and abs(uses.mean() - rf.mean()) < 0.01,
        corr=corr, corr_reference=corr_ref, mean_uses=float(uses.mean()), mean_r=float(rf.mean()))


def by_freq(rws):
    out = np.zeros(3)
    for i in rws:
        fs = {freq[c] for c in cats[i]}
        out[0 if "r" in fs else 1 if "c" in fs else 2] += 1
    return out / out.sum()


fr, ff = by_freq(np.concatenate(ref)), by_freq(rows)
r.check("share of samples with a rare / common / only-frequent category", tv(ff, fr) < 0.02,
        forebay=str(np.round(ff, 3)), reference=str(np.round(fr, 3)), tv=tv(ff, fr))
C = max(max(c) for c in cats) + 1
def cat_dist(rws):
    h = np.zeros(C)
    for i in rws:
        h[cats[i]] += 1
    return h
cf, cr = cat_dist(rows), cat_dist(np.concatenate(ref))
r.check("category distribution of samples (TV)", tv(cf, cr) < 0.06, tv=tv(cf, cr))
hom = np.mean([len(set(land[b])) == 1 for b in rows.reshape(-1, B)])
r.check("batches of one orientation", hom >= 0.99, share=float(hom), well_formed=float(v.steps["well_formed"].mean()))
it = pipe.to_torch("cuda:0").steps()
got = []
for i, (_, b) in enumerate(it):
    got.append(b["row"].tolist())
    if i == 3:
        break
it.close()
r.check("engine rows == plan.view() rows", got == rows[: 4 * B].reshape(4, B).tolist())
# detectron2's train input: ResizeShortestEdge((640..800 step 32), max_size 1333, "choice") + flip, the
# batch padded to its largest image rounded up to 32 (ImageList.from_tensors(size_divisibility=32)).
SHORT = tuple(range(640, 801, 32))


def d2_shape(h, w, short, max_size=1333):  # detectron2 ResizeShortestEdge.get_output_shape
    scale = short / min(h, w)
    nh, nw = (short, scale * w) if h < w else (scale * h, short)
    if max(nh, nw) > max_size:
        k = max_size / max(nh, nw)
        nh, nw = nh * k, nw * k
    return int(nh + 0.5), int(nw + 0.5)


tp = forebay_loader.train_pipeline(uri, B)
sizes, canv_ok, pad_ok, flips, pix = [], True, True, [], []
attrs = tp.plan.attributes()
from PIL import Image  # noqa: E402

import zipfile  # noqa: E402

import pyarrow as pa  # noqa: E402
import pyarrow.ipc as ipc  # noqa: E402
from forebay._manifest import read_rows  # noqa: E402

mrows = read_rows(os.path.join(uri, "_forebay"), None)
objs = ipc.open_file(pa.py_buffer(zipfile.ZipFile(forebay.Dataset(uri).manifest_path()).read("objects.arrow"))).read_all()
opaths = objs.column(objs.column_names[0]).to_pylist()
src_obj = np.asarray(mrows["image_object"])
it = tp.to_torch("cuda:0").steps()
for k, (_, b) in enumerate(it):
    x, sz = b["image"], b["image_size"].numpy()
    canv_ok &= x.shape[2] == -(-sz[:, 0].max() // 32) * 32 and x.shape[3] == -(-sz[:, 1].max() // 32) * 32
    for i, row in enumerate(b["row"]):
        h, w = int(sz[i, 0]), int(sz[i, 1])
        pad_ok &= bool((x[i, :, h:] == 0).all()) and bool((x[i, :, :, w:] == 0).all())
        sizes.append((h, w, int(attrs["height"][row]), int(attrs["width"][row])))
        if k < 3:
            path = opaths[int(src_obj[row])]
            path = path if os.path.isabs(path) else ("/" + path if not os.path.exists(os.path.join(uri, path)) else os.path.join(uri, path))
            im = Image.open(path).convert("RGB").resize((w, h), Image.BILINEAR)  # detectron2 ResizeTransform
            ref = np.asarray(im).astype(np.float32)
            got = x[i, :, :h, :w].permute(1, 2, 0).cpu().numpy().astype(np.float32)
            d0, d1 = np.abs(got - ref).mean(), np.abs(got - ref[:, ::-1]).mean()
            flips.append(d1 < d0)
            pix.append(min(d0, d1))
    if k == 40:
        break
it.close()
ok_shape = all((h, w) in {d2_shape(H, W, s) for s in SHORT} for h, w, H, W in sizes)
r.check("each image's size is detectron2's for one of the short sides (max_size 1333)", ok_shape, images=len(sizes))
short_drawn = [min(h, w) if max(h, w) < 1333 else None for h, w, _, _ in sizes]
sd = [s_ for s_ in short_drawn if s_ is not None]
r.check("short side ~ uniform over (640..800 step 32)", tv(frequencies([SHORT.index(min(SHORT, key=lambda c: abs(c - s_)))
                                                                         for s_ in sd], len(SHORT)),
                                                            np.ones(len(SHORT)) / len(SHORT)) < expected_tv(len(sd), len(SHORT)) * 3,
        images=len(sd))
r.check("batch canvas == largest image rounded up to 32 (size_divisibility)", bool(canv_ok))
r.check("padding is zero; images top-left", bool(pad_ok))
r.check("pixels vs PIL bilinear resize of the (flipped) image (mean abs, uint8)", np.mean(pix) < 4, mean=float(np.mean(pix)),
        flipped_share=float(np.mean(flips)))
# Instances (boxes, polygon masks) moved with the image, vs detectron2's transform_instance_annotations
# arithmetic (ResizeTransform x * new_w / w; HFlipTransform x -> new_w - x) on each image's own size.
lvis_json = sys.argv[2] if len(sys.argv) > 2 else None
if lvis_json:
    import json as _json

    d = _json.load(open(lvis_json))
    size = {im["id"]: (im["width"], im["height"]) for im in d["images"]}
    meta = _json.load(open(os.path.join(uri, "lvis_meta.json")))
    ip = forebay_loader.instances_pipeline(uri, lvis_json, B)
    ins = next(m for m in ip._maps if isinstance(m, forebay_loader.Instances))
    it = ip.to_torch("cuda:0").steps()
    err, n_poly, n_flip = 0.0, 0, 0
    for k, (_, b) in enumerate(it):
        for j, r_ in enumerate(b["row"]):
            W, H = size[meta["image_id"][int(r_)]]
            nh, nw = (int(x) for x in np.asarray(b["image_size"])[j])
            f = bool(np.asarray(b["flip"])[j])
            n_flip += f
            boxes, _, polys = ins.items[int(r_)]
            for inst, got in zip(polys, b["polygons"][j]):
                for pg, g in zip(inst, got):
                    e = np.stack([pg[:, 0] * nw / W, pg[:, 1] * nh / H], -1)
                    if f:
                        e[:, 0] = nw - e[:, 0]
                    err = max(err, float(np.abs(e - g).max()))
                    n_poly += 1
            eb = boxes * np.array([nw / W, nh / H, nw / W, nh / H])
            if f:
                eb = np.stack([nw - eb[:, 2], eb[:, 1], nw - eb[:, 0], eb[:, 3]], -1)
            err = max(err, float(np.abs(eb - b["boxes"][j]).max()) if len(eb) else 0.0)
        if k == 4:
            break
    it.close()
    r.check("instances (polygon masks, boxes) == detectron2's resize / flip of the annotations", err < 1e-3,
            max_px=err, polygons=n_poly, flipped_images=int(n_flip))
# The optimized torch loader's GPU resize, flip and padding against detectron2's PIL resize, sizes given.
import reference_optimized as O  # noqa: E402
import torch  # noqa: E402

from _bench import source_paths  # noqa: E402

_paths, _rng, _pix, _pad = source_paths(uri), np.random.default_rng(0), [], True
_ds = O.Decoded(_paths, lambda h, w: d2_shape(h, w, int(_rng.choice(SHORT))))
for k in range(3):
    samples = [_ds[int(i)] for i in _rng.integers(0, len(_paths), B)]
    out = O.image_list(samples)
    for (x, (h, w), flip), y in zip(samples, out):
        want = np.asarray(Image.fromarray(x.permute(1, 2, 0).numpy()).resize((w, h), Image.BILINEAR)).astype(np.float32)
        got = y[:, :h, :w].permute(1, 2, 0).cpu().numpy()
        _pix.append(np.abs(got - (want[:, ::-1] if flip else want)).mean())
        _pad &= not (y[:, h:].any() or y[:, :, w:].any())
r.check("optimized torch: pixels vs PIL bilinear resize of the (flipped) image (mean abs, uint8), zero padding",
        np.mean(_pix) < 4 and bool(_pad), mean=float(np.mean(_pix)), worst=float(max(_pix)))
r.gap("instance masks are polygons in output pixels (detectron2 PolygonMasks); rasterising to bitmasks is the model's")
r.done()
