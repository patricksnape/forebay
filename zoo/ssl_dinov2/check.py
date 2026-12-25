"""DINOv2: the project's own transform and masks vs forebay_loader.py. The random choices are compared as distributions
(crop area and aspect, flips, which images each colour change touches, how many patches are masked), the pixels one by
one: forebay's crops against Pillow's bicubic on the same boxes, and its colours against torchvision's functions with
the same draws.
python zoo/ssl_dinov2/check.py IMAGE_FOLDER INDEX_DIR DINOV2_DIR"""
import os
import random
import sys

import numpy as np
import torch
import torchvision.transforms.v2.functional as TF
from PIL import Image
from torchvision.datasets import ImageFolder

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from _harness import Report  # noqa: E402

import forebay  # noqa: E402
import forebay_loader as L  # noqa: E402
import reference  # noqa: E402
import reference_optimized as O  # noqa: E402
from forebay import augment as A  # noqa: E402
from forebay.random import salted  # noqa: E402
from forebay.sources import draw_salt  # noqa: E402

folder, index_dir, clone = sys.argv[1:4]
reference.use(clone)
r = Report("ssl_dinov2")
if not os.path.exists(os.path.join(index_dir, "_forebay")):
    forebay.index.files(index_dir, os.path.join(folder, "*/*.jpg"), fields_from_path=forebay.index.PARENT)
VIEWS = ("global1", "global2", *L.LOCAL)
B, STEPS = 64, 40


def key(view, what):
    """The first image's crop and flip have no prefix."""
    return what if view == VIEWS[0] else f"{view}_{what}"



def ks(a, b):
    a, b = np.sort(a), np.sort(b)
    g = np.concatenate([a, b])
    d = np.abs(np.searchsorted(a, g, "right") / len(a) - np.searchsorted(b, g, "right") / len(b)).max()
    return float(d), float(1.63 * np.sqrt((len(a) + len(b)) / (len(a) * len(b))))  # 1% level


# 1. What upstream's transform draws, recorded from its own code on images of the dataset's sizes.
ds = forebay.Dataset(index_dir)
att = forebay.attributes(ds)
sizes = np.stack([att["width"], att["height"]], 1)
aug = reference.augmentation()
rng = np.random.default_rng(0)
some = sizes[rng.integers(0, len(sizes), 6000)]


def boxes(crop):
    b = np.asarray([crop.get_params(torch.empty(1).expand(3, int(h), int(w)), crop.scale, crop.ratio)
                    for w, h in some], float)
    return b[:, 2] * b[:, 3] / some.prod(1), np.log(b[:, 3] / b[:, 2])


torch.manual_seed(0)
want = {"global": boxes(aug.geometric_augmentation_global.transforms[0]),
        "local": boxes(aug.geometric_augmentation_local.transforms[0])}


def rates(compose, n=4000):
    """How often each of upstream's colour steps runs, from the calls its transform makes."""
    import torchvision.transforms.functional as F

    seen = dict.fromkeys(("adjust_hue", "rgb_to_grayscale", "gaussian_blur", "solarize"), 0)
    keep = {k: getattr(F, k) for k in seen}
    for k in seen:
        def call(img, *a, _k=k, **kw):
            seen[_k] += 1
            return img
        setattr(F, k, call)
    try:
        im = Image.new("RGB", (8, 8), (90, 120, 200))
        for _ in range(n):
            compose(im)
    finally:
        for k, f in keep.items():
            setattr(F, k, f)
    return [seen[k] / n for k in seen]


up = {"global1": rates(aug.global_transfo1), "global2": rates(aug.global_transfo2), "local0": rates(aug.local_transfo)}

# 2. Forebay's draws, from delivered batches.
it = L.pipeline(index_dir, B).to_torch("cuda:0").steps()
got, first = {v: [] for v in VIEWS}, None
flips, masks, counts, rows, draws = {v: [] for v in VIEWS}, [], [], [], []
for _ in range(STEPS):
    _, b = next(it)
    first = first or {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
    rows.append(np.asarray(b["row"]))
    draws.append(np.asarray(b["draw"]))
    for v in VIEWS:
        got[v].append(np.asarray(b[key(v, "crop")]))
        flips[v].append(np.asarray(b[key(v, "flip")]))
    for v in VIEWS[:2]:
        masks.append(b[f"{v}_mask"].cpu())
        counts.append(np.asarray(b[f"{v}_mask_count"]))
it.close()
rows, draws = np.concatenate(rows), np.concatenate(draws)
for kind, views in (("global", VIEWS[:2]), ("local", L.LOCAL)):
    c = np.concatenate([np.concatenate(got[v]) for v in views])
    whole = np.concatenate([sizes[rows].prod(1)] * len(views))
    for name, mine, theirs in (("area", c[:, 2] * c[:, 3] / whole, want[kind][0]),
                               ("log aspect", np.log(c[:, 2] / c[:, 3]), want[kind][1])):
        d, crit = ks(mine, theirs)
        r.check(f"{kind} crops: {name} (KS)", d < crit, ks=d, critical=crit)
f = np.concatenate([np.concatenate(v) for v in flips.values()])
r.check("flip rate (0.5)", abs(f.mean() - 0.5) < 0.015, forebay=float(f.mean()))
same = max(float((np.concatenate(got[a]) == np.concatenate(got[b])).all(1).mean())
           for i, a in enumerate(VIEWS) for b in VIEWS[:i])
r.check("no two crops of an image share a box", same < 0.005, most_equal=same)

LOOKS = {"global1": L.look(224, (0.32, 1.0), 0.0), "global2": L.look(224, (0.32, 1.0), 0.9, 0.2),
         "local0": L.look(96, (0.05, 0.32), 0.5)}
SALT = {v: draw_salt(None if v == "global1" else v) for v in VIEWS}
for v, ops in LOOKS.items():
    p = A.params(ops[2:], salted(np.arange(20000), SALT[v]), 224, 224)
    mine = [float((p["cj_order"] != A._NONE).any(1).mean()),
            float(p["gray"].mean()), float(p["blur_on"].mean()), float((p["solarize"] < 2).mean())]
    r.check(f"{v}: how often jitter, grey, blur, solarise run", max(abs(a - b) for a, b in zip(mine, up[v])) < 0.025,
            forebay=np.round(mine, 3).tolist(), dinov2=np.round(up[v], 3).tolist())

# 3. Pixels: crops against Pillow on forebay's boxes, colours against torchvision with forebay's draws.
plan = forebay.Plan(ds, global_batch_size=B, seed=0)
plain = forebay.Pipeline(plan, forebay.Image(name="global1"), *[forebay.Image(name=v, random_group=v) for v in VIEWS[1:]])
plain = plain.transform(*LOOKS["global1"][:2], columns=VIEWS[:2]).transform(*LOOKS["local0"][:2], columns=L.LOCAL)
it = plain.to_torch("cuda:0").steps()
_, raw = next(it)
it.close()
files = [p for p, _ in ImageFolder(folder).samples]
off, col = [], []
for v in LOOKS:
    x = raw[v]
    for i in range(16):
        im = Image.open(files[int(raw["row"][i])]).convert("RGB")
        bx, by, bw, bh = (float(t) for t in raw[key(v, "crop")][i])
        ref = im.resize(x.shape[-2:][::-1], Image.BICUBIC, box=(bx, by, bx + bw, by + bh))
        ref = TF.pil_to_tensor(ref)
        ref = ref.flip(-1) if bool(raw[key(v, "flip")][i]) else ref
        off.append(float((x[i].cpu().float() - ref.float()).abs().mean()))
    y = A.reference(x, LOOKS[v][2:], salted(np.asarray(raw["draw"]), SALT[v]))
    col.append(float((y - first[v]).abs().max()))
r.check("crops == Pillow's bicubic on the same boxes (mean levels)", float(np.mean(off)) < 1.5, mean=float(np.mean(off)),
        worst_image=max(off))
r.check("colours == torchvision's functions with the same draws (max, normalised units)", max(col) < 0.02, worst=max(col))

# 4. Masks: DINOv2's generator, at the ratios its collate draws.
random.seed(0)
gen = reference.mask_generator()
tokens = reference.GRID**2
theirs = np.asarray([gen(int(tokens * random.uniform(*reference.MASK_RATIO))).sum() for _ in range(4000)])
m, n = torch.cat(masks), np.concatenate(counts)
r.check("mask counts are the masks' sums", bool((m.sum(1).numpy() == n).all()))
r.check("share of masked crops (0.5)", abs((n > 0).mean() - 0.5) < 0.03, forebay=float((n > 0).mean()))
d, crit = ks(n[n > 0], theirs)
r.check("masked patches per masked crop (KS)", d < crit, ks=d, critical=crit, forebay=float(n[n > 0].mean()),
        dinov2=float(theirs.mean()))

# 5. The optimized torch loader's batched colours against torchvision's functions, image by image.
x = raw["global1"].float() / 255
g = torch.Generator().manual_seed(0)
order = torch.rand(B, 4, generator=g).argsort(1)
fac = torch.empty(B, 4).uniform_(0.6, 1.4, generator=g)
fac[:, 3] = (fac[:, 3] - 1) / 4
fns = (TF.adjust_brightness, TF.adjust_contrast, TF.adjust_saturation, TF.adjust_hue)
ref = []
for i in range(B):
    y = x[i]
    for o in order[i].tolist():
        y = fns[o](y, float(fac[i, o]))
    ref.append(y)
d = float((O.jitter(x, order, fac) - torch.stack(ref)).abs().max())
sg = torch.empty(B).uniform_(0.1, 2, generator=g)
e = float((O.blur(x, sg.cuda()) - torch.stack([TF.gaussian_blur(x[i], [9, 9], [float(sg[i])] * 2) for i in range(B)]))
          .abs().max())
s = float((O.solarize(x) - TF.solarize(x, 128 / 255)).abs().max())
r.check("optimized torch: batched jitter, blur, solarise == torchvision's (max)", max(d, e, s) < 2e-3, jitter=d, blur=e,
        solarise=s)
r.done()
