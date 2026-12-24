"""A worked conversion check: a torchvision ImageFolder loader against its forebay pipeline.

    python check_example.py IMAGEFOLDER_ROOT [SCRATCH_DIR]

The reference is the usual torchvision recipe: RandomResizedCrop + RandomHorizontalFlip + Normalize for
training, Resize + CenterCrop + Normalize for evaluation. The checks are the ones a conversion needs:

1. rows and labels, exactly (every file once, the same class name for each);
2. evaluation pixels, within a stated tolerance, image by image (resize filters differ slightly);
3. the random crop and flip, by distribution (forebay and torch draw from different RNGs);
4. shapes, dtypes and keys; 5. no failed or replaced samples.

Copy it and change the two `reference_*` functions and the two `forebay_*` functions for your loader.
"""
import os
import sys

import forebay
import numpy as np
import torch
import torchvision.transforms.v2 as T
from PIL import Image
from torchvision.datasets import ImageFolder

ROOT = os.path.abspath(sys.argv[1])
SCRATCH = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else "forebay_check")
SIZE, RESIZE = 64, 73  # (output size; evaluation short side before the centre crop)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SCALE, RATIO = (0.08, 1.0), (3 / 4, 4 / 3)
failed = []


def check(name, ok, **numbers):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  " + "  ".join(f"{k}={v}" for k, v in numbers.items()))
    if not ok:
        failed.append(name)


# --- the original loader

def reference_eval():
    return T.Compose([T.Resize(RESIZE), T.CenterCrop(SIZE), T.ToImage(), T.ToDtype(torch.float32, scale=True),
                      T.Normalize(MEAN, STD)])


ref = ImageFolder(ROOT)  # (classes: sorted folder names)

# --- the forebay version. index.files labels by parent folder, as ImageFolder does, and records each local
# image's width and height from its header, so batches report the crop box and flip each sample drew.
forebay.index.files(os.path.join(SCRATCH, "ds"), [os.path.abspath(p) for p, _ in ref.samples], fields_from_path=forebay.index.PARENT)
ds = forebay.Dataset(os.path.join(SCRATCH, "ds"))
assert "width" in forebay.attributes(ds), "no image sizes: index with index.table and sizes"


def forebay_train(seed=0):
    plan = forebay.Plan(ds, global_batch_size=64, seed=seed)
    return forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label")).transform(forebay.RandomResizedCrop(SIZE, scale=SCALE, ratio=RATIO), forebay.HFlip(), forebay.Normalize(MEAN, STD))


def forebay_eval():
    plan = forebay.Plan(ds, global_batch_size=64, shuffle=forebay.Shuffle.NONE, last=forebay.Last.PARTIAL)
    return (forebay.Pipeline(plan, forebay.Image(dct_scaling=False, resize_on=forebay.ResizeOn.CPU), forebay.Fields("label"))
            .transform(forebay.Resize(RESIZE), forebay.CenterCrop(SIZE), forebay.Normalize(MEAN, STD)))


keys = forebay.row_keys(ds)  # (row -> the path it was indexed from)
n = len(keys)

# 1. Rows and labels: one evaluation pass holds every file exactly once, each with its class.
ev = forebay_eval()
attr_names = forebay.attributes(ds).names
# (a labelled path template stores the codes in `label` and the folder names in `class`; a string `label` column
# of index.table holds its own names)
names = attr_names["class"] if "class" in attr_names else attr_names["label"]
check("class names", list(names) == ref.classes, forebay=list(names), torch=ref.classes)
ref_label = {os.path.abspath(path): ref.classes[y] for path, y in ref.samples}
seen, wrong = [], 0
dev = "cuda:0" if forebay.gpu_available() else None
out = ev.to_torch(dev, max_failures=0) if dev else ev.to_numpy(max_failures=0)
images = {}
for _, b in out.epoch(0):
    for i, r in enumerate(b["row"]):
        seen.append(r)
        wrong += names[int(b["label"][i])] != ref_label[keys[r]]
        images[r] = torch.as_tensor(np.asarray(b["image"][i].cpu() if dev else b["image"][i]))
    check_keys = sorted(b)
check("every row once per evaluation epoch", sorted(seen) == list(range(n)), rows=len(seen), files=n)
check("labels per row", wrong == 0, mismatched=wrong)

# 2. Evaluation pixels, in 0-255 units after undoing Normalize.
tf = reference_eval()
std = torch.tensor(STD)[:, None, None] * 255
diffs, psnr = [], []
for r, got in images.items():
    want = tf(Image.open(keys[r]).convert("RGB"))
    d = ((got.float() - want) * std).abs()
    diffs.append((float(d.mean()), float(d.max())))
    psnr.append(float(10 * np.log10(255 ** 2 / max(float((d ** 2).mean()), 1e-12))))
mean_d = float(np.mean([m for m, _ in diffs]))
check("evaluation pixels (mean abs diff < 2 levels, PSNR > 30 dB)", mean_d < 2 and min(psnr) > 30,
      mean_levels=round(mean_d, 2), worst_max=round(max(x for _, x in diffs), 1),
      min_psnr_db=round(min(psnr), 1))

# 3. Random crop and flip, by distribution: forebay's drawn boxes against torchvision's own draws on the same
# rows (the same image sizes), over about 10k samples. Several tests at the 1% level fail by chance now and then:
# rerun with another seed before calling a difference real; a real one keeps failing and grows with n.
sizes = [Image.open(k).size for k in keys]
area_f, aspect_f, flips, drawn_rows = [], [], [], []
it = forebay_train(seed=int(os.environ.get("SEED", 0))).to_numpy().steps()
for _ in range(max(1, 10_000 // 64)):
    _, b = next(it)
    for i, r in enumerate(b["row"]):
        W, H = sizes[r]
        x, y, w, h = np.asarray(b["crop"][i], np.float64)
        area_f.append(w * h / (W * H))
        aspect_f.append(np.log(w / h))
        flips.append(bool(b["flip"][i]))
        drawn_rows.append(r)
    assert b["failures"] == 0
it.close()
area_t, aspect_t = [], []
for r in drawn_rows:
    W, H = sizes[r]
    _, _, h, w = T.RandomResizedCrop.get_params(Image.new("RGB", (W, H)), list(SCALE), list(RATIO))  # (t, l, h, w)
    area_t.append(w * h / (W * H))
    aspect_t.append(np.log(w / h))


def ks(a, b):
    a, b = np.sort(a), np.sort(b)
    g = np.concatenate([a, b])
    d = np.abs(np.searchsorted(a, g, "right") / len(a) - np.searchsorted(b, g, "right") / len(b)).max()
    return float(d), float(1.63 * np.sqrt((len(a) + len(b)) / (len(a) * len(b))))  # (1% level)


for name, f, t in (("crop area share", area_f, area_t), ("crop log aspect", aspect_f, aspect_t)):
    d, crit = ks(f, t)
    check(f"{name} (KS, 1% level)", d < crit, ks=round(d, 3), critical=round(crit, 3), n=len(f))
p = float(np.mean(flips))
check("flip rate 0.5", abs(p - 0.5) < 3 * np.sqrt(0.25 / len(flips)), rate=round(p, 3), n=len(flips))

# 4. What the training loop reads.
check("batch keys", {"image", "label", "row", "failures"} <= set(check_keys), keys=check_keys)

print("\nall checks passed" if not failed else f"\n{len(failed)} failed: {failed}")
sys.exit(1 if failed else 0)
