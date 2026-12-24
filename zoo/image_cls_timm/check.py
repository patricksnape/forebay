"""Image classification (timm ImageNet recipe): timm create_transform(rand-m9-mstd0.5-inc1,
re_prob 0.25 pixel) + Mixup(0.8, 1.0) vs forebay image engine + augment(RandAugment, Normalize,
RandomErasing) + mixup. Distributions of every random decision vs timm's own recorded ones (op
choice, applied rate, magnitudes, erasing rate / area, mixup lambdas, CutMix share), and the
pixels: forebay's output == timm's PIL ops applied to forebay's own crop with forebay's draws.
python zoo/image_cls_timm/check.py IMAGE_LANCE"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from _harness import Report, frequencies, tv  # noqa: E402

import forebay  # noqa: E402
import forebay_loader as L  # noqa: E402
import reference  # noqa: E402
from forebay import augment as A  # noqa: E402
from forebay import mixup as MX  # noqa: E402
from forebay import randaugment as R  # noqa: E402

uri = sys.argv[1]
r = Report("image_cls_timm")


def ks(a, b):
    a, b = np.sort(a), np.sort(b)
    g = np.concatenate([a, b])
    d = np.abs(np.searchsorted(a, g, "right") / len(a) - np.searchsorted(b, g, "right") / len(b)).max()
    return float(d), float(1.63 * np.sqrt((len(a) + len(b)) / (len(a) * len(b))))  # 1% level


# 1. RandAugment decisions.
from PIL import Image  # noqa: E402

n = 20000
pil = [Image.new("RGB", (224, 224), (100, 120, 140))] * n
log = reference.record_randaugment(pil)
names = list(R.NAMES)
t_choice = frequencies([names.index(o) for o, _, _ in log], len(names))
t_applied = np.mean([a for _, a, _ in log])
t_mag = np.asarray([m for _, a, m in log if a])
chosen, applied, mags, _ = R.decisions(L.RA, np.arange(n))
f_choice = frequencies(chosen.reshape(-1), len(names))
d_choice = tv(t_choice, f_choice)
r.check("RandAugment op choice (TV over 15 ops)", d_choice < 0.02, tv=d_choice)
r.check("RandAugment applied share (p 0.5)", abs(applied.mean() - t_applied) < 0.01, forebay=float(applied.mean()),
        timm=float(t_applied))
d, crit = ks(mags[applied], t_mag)
r.check("RandAugment magnitudes N(9, 0.5) clipped (KS)", d < crit, ks=d, critical=crit,
        forebay_mean=float(mags[applied].mean()), timm_mean=float(t_mag.mean()))

# 2. Pixels: forebay's output (un-normalised) == timm's PIL ops on forebay's own crops.
import timm.data.auto_augment as AA  # noqa: E402

raw_p = L.pipeline(uri, batch=64, augment=False)
aug_p = L.pipeline(uri, batch=64, mixup=False)
it = raw_p.to_torch("cuda:0").steps()
_, rb = next(it)
it.close()
it = aug_p.to_torch("cuda:0").steps()
_, ab = next(it)
it.close()
draws = ab["draw"]
ops, args = R.draws(L.RA, draws)
mean = torch.tensor(L.MEAN, device="cuda")[:, None, None]
std = torch.tensor(L.STD, device="cuda")[:, None, None]
pr = A.params([L.RA, forebay.Normalize(L.MEAN, L.STD), L.ERASE], draws, 224, 224)
worst, off = 0.0, []
for i in range(len(draws)):
    im = Image.fromarray(rb["image"][i].permute(1, 2, 0).cpu().numpy())
    for j in range(ops.shape[1]):
        if ops[i, j] < 0:
            continue
        name, a = L.RA.ops[ops[i, j]], args[i, j]
        a = int(a) if name in ("PosterizeIncreasing", "SolarizeIncreasing", "SolarizeAdd") else float(a)
        if name == "PosterizeIncreasing" and a == 0:
            im = Image.new("RGB", im.size)
            continue
        kw = dict(fillcolor=L.RA.fill, resample=Image.BILINEAR)
        im = AA.NAME_TO_OP[name](im, *((a,) if AA.LEVEL_TO_ARG[name] is not None else ()), **kw)
    ref = torch.from_numpy(np.asarray(im)).permute(2, 0, 1).cuda().float()
    got = (ab["image"][i] * std + mean) * 255
    keep = torch.ones(224, 224, dtype=torch.bool, device="cuda")
    yi, xi, h, w = (int(v) for v in pr["erase"][i])
    keep[yi:yi + h, xi:xi + w] = False
    dd = (got - ref).abs()[:, keep]
    worst = max(worst, float(dd.max()))
    off.append(float((dd > 1.01).float().mean()))
r.check("pixels == timm PIL ops on the same crops (outside erased boxes)", np.mean(off) < 1e-4,
        max_abs_levels=worst, share_off_by_more_than_1=float(np.mean(off)))

# 3. RandomErasing.
te = reference.record_erasing(20000)
pe = A.params([L.ERASE], np.arange(20000), 224, 224)["erase"]
fa = (pe[:, 2] * pe[:, 3]) / (224 * 224)
r.check("erasing rate (0.25)", abs((fa > 0).mean() - (te > 0).mean()) < 0.015, forebay=float((fa > 0).mean()),
        timm=float((te > 0).mean()))
d, crit = ks(fa[fa > 0], te[te > 0])
r.check("erased area share (KS)", d < crit, ks=d, critical=crit)

# 4. Mixup.
tm = reference.record_mixup(20000)
mx = forebay.Mixup(num_classes=1000)
fm = [MX.params(mx, np.arange(8 * s, 8 * s + 8), 224, 224) for s in range(20000)]
tcut = np.mean([c for _, c in tm])
fcut = np.mean([p["cutmix"][0] for p in fm])
r.check("CutMix share (switch_prob 0.5)", abs(tcut - fcut) < 0.015, forebay=float(fcut), timm=float(tcut))
d, crit = ks(np.asarray([p["lam"][0] for p in fm if not p["cutmix"][0]]), np.asarray([lam for lam, c in tm if not c]))
r.check("mixup lambda Beta(0.8, 0.8) (KS)", d < crit, ks=d, critical=crit)
# timm's batch lambda for CutMix is corrected on the box: compare the corrected values.
tl = []
rs = np.random.RandomState(1)
for lam, c in tm:
    if c:
        np.random.set_state(rs.get_state())
        from timm.data.mixup import cutmix_bbox_and_lam
        tl.append(cutmix_bbox_and_lam((224, 224), lam)[1])
        rs.set_state(np.random.get_state())
d, crit = ks(np.asarray([p["lam"][0] for p in fm if p["cutmix"][0]]), np.asarray(tl))
r.check("CutMix lambda after box correction (KS)", d < crit, ks=d, critical=crit)
# Delivered batch: soft targets.
it = L.pipeline(uri, batch=64, num_classes=1000).to_torch("cuda:0").steps()
_, mb = next(it)
it.close()
r.check("delivered soft targets [B, 1000] sum to 1", tuple(mb["target"].shape) == (64, 1000)
        and bool(torch.allclose(mb["target"].sum(1), torch.ones(64, device="cuda"), atol=1e-5)))
# The optimized torch loader's image path against timm's, with the same draws: the crop, flip and RandAugment.
import random as _random  # noqa: E402

import reference_optimized as O  # noqa: E402
from PIL import Image as _Image  # noqa: E402

from _bench import source_paths  # noqa: E402

_paths, _d = source_paths(uri), []
timm_tf = reference.transform().transforms[:3]  # (crop, flip, RandAugment)
opt_tf = [O.TensorCrop(timm_tf[0]), *timm_tf[1:]]
for i in range(0, len(_paths), len(_paths) // 128):
    out = []
    for x, tf in ((_Image.open(_paths[i]).convert("RGB"), timm_tf), (O.read_rgb(_paths[i]), opt_tf)):
        _random.seed(i), np.random.seed(i), torch.manual_seed(i)
        for t in tf:
            x = t(x)
        out.append(np.asarray(x).astype(np.float32))
    _d.append(np.abs(out[0] - out[1]).mean())
r.check("optimized torch: crop, flip and RandAugment == timm's on PIL (mean abs, uint8 levels)", np.mean(_d) < 1,
        mean=float(np.mean(_d)), worst=float(max(_d)), images=len(_d))
r.gap("timm picks bilinear or bicubic per geometric RandAugment op at random; forebay bilinear")
r.gap("RandomResizedCrop: timm resizes with PIL bicubic (antialiased) on the decoded image; forebay's engine "
      "decodes at a reduced DCT scale and resizes on the GPU (equal distribution of crops, not equal pixels)")
r.gap("Pillow >= 10 rejects PosterizeIncreasing at m10 (0 bits): timm raises; forebay gives black")
r.done()
