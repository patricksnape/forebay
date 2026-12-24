"""CLIP on webdataset shards: OpenCLIP's wds pipeline vs forebay (forebay.index.shards + image + text).
Checks: every key once per epoch in both; for the same keys, identical caption tokens and eval
images close (forebay bilinear + libjpeg-turbo vs PIL bicubic); captions chosen among a sample's
alternatives uniformly (forebay.text.Choice) and deterministically; train crops at scale (0.9, 1).
python zoo/clip_wds/check.py SHARDS_DIR (from prepare.py)"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Report  # noqa: E402

import forebay  # noqa: E402
import forebay_loader  # noqa: E402
import reference  # noqa: E402

root = sys.argv[1]
B = 50
r = Report("clip_wds")
tok = reference.tokenizer()
from forebay.text import column_strings  # noqa: E402
from forebay._manifest import read_manifest  # noqa: E402

t, _, _ = read_manifest(root)
source = list(t["key"])  # tar member key per row (prefix of key.jpg)
ref = {}
for k, img, txt in ((k, i, x) for kk, ii, tt in reference.loader(root, B, train=False) for k, i, x in zip(kk, ii, tt)):
    ref[k] = (img, txt)
p = forebay_loader.pipeline(root, B, False, tok, shuffle=forebay.Shuffle.NONE)
it = p.to_torch("cuda:0").steps()
seen, tok_eq, ps = [], 0, []
n = len(source)
for i, (_, b) in enumerate(it):
    for j, row in enumerate(b["row"]):
        key = os.path.basename(source[int(row)])
        seen.append(key)
        img, txt = ref[key]
        tok_eq += int(torch.equal(b[forebay.keys.tokens_of("txt")][j], txt))
        x = b["image"][j].float().cpu()
        ps.append(float(10 * np.log10((4.0 ** 2) / max(((x - img) ** 2).mean().item(), 1e-12))))
    if len(seen) >= n:
        break
it.close()
r.check("every key once per epoch (forebay; reference too)", sorted(seen[:n]) == sorted(ref), keys=len(set(seen[:n])),
        reference=len(ref))
r.check("caption tokens identical for the same key", tok_eq == len(seen), equal=tok_eq, of=len(seen))
r.check("eval images close to OpenCLIP's (PSNR on normalised range ~4)", np.median(ps) > 25, median_db=float(np.median(ps)),
        p5_db=float(np.percentile(ps, 5)))
# Training images: open_clip's train transform is a random resized crop of 90 to 100% of the area, with no flip.
import open_clip  # noqa: E402

names = [type(t).__name__ for t in open_clip.image_transform(224, is_train=True).transforms]
it = forebay_loader.pipeline(root, B, True, tok).to_torch("cuda:0").steps()
flips = np.concatenate([np.asarray(next(it)[1]["flip"]) for _ in range(10)])
it.close()
r.check("training images flipped as often as open_clip's (never)", not flips.any() and "RandomHorizontalFlip" not in names,
        flipped=float(flips.mean()), open_clip=str(names))
# forebay.text.Tokenizer (HF tokenizers in Rust, CLIP's tokenizer.json) == open_clip's tokenizer on every
# caption of every sample (the primed + tuned bench row uses it: no tokenizer processes).
all_caps = [a.strip() for c in column_strings(forebay.Dataset(root), "captions") for a in (c or "").split("\n") if a.strip()]
ftok = forebay.text.Tokenizer.clip()
same = sum(int((tok(all_caps[i:i + 256]).numpy() == ftok(all_caps[i:i + 256])).all(1).sum())
           for i in range(0, len(all_caps), 256))
r.check("forebay.text.Tokenizer.clip() tokens == open_clip's (every caption)", same == len(all_caps), equal=same,
        of=len(all_caps))
# Choice: uniform over each sample's captions, deterministic per draw key.
caps = column_strings(forebay.Dataset(root), "captions")
pc = forebay_loader.pipeline(root, B, True, None, column="captions", ops=(forebay.text.Choice("\n"),))
it = pc.to_torch("cuda:0").steps()
picks, again = [], []
for i, (_, b) in enumerate(it):
    for j, row in enumerate(b["row"]):
        alts = [a.strip() for a in caps[int(row)].split("\n") if a.strip()]
        if len(alts) == 5:  # (some COCO images have 6 or 7 captions)
            picks.append(alts.index(b["captions"][j]))
    if i == 39:
        break
it.close()
h = np.bincount(picks, minlength=5) / len(picks)
sd = float(np.sqrt(0.2 * 0.8 / len(picks)))
r.check("Choice picks among a sample's 5 captions uniformly", np.abs(h - 0.2).max() < 4 * sd,
        shares=str(np.round(h, 3)), noise_sd=sd, n=len(picks))
it = pc.to_torch("cuda:0").steps()
for i, (_, b) in enumerate(it):
    for row, c in zip(b["row"], b["captions"]):
        alts = [a.strip() for a in caps[int(row)].split("\n") if a.strip()]
        if len(alts) == 5:
            again.append(alts.index(c))
    if i == 39:
        break
it.close()
r.check("Choice is deterministic (second run identical)", again == picks)
# The optimized torch loader's crops against open_clip's own transform, with the same draws.
import glob  # noqa: E402

import reference_optimized as O  # noqa: E402
import webdataset as wds  # noqa: E402

tf = open_clip.image_transform(224, is_train=True).transforms
crop, d = tf[0], []
for k, s in enumerate(wds.WebDataset(sorted(glob.glob(os.path.join(root, "*.tar"))), shardshuffle=False)):
    if k == 128:
        break
    import io

    from PIL import Image

    torch.manual_seed(k)
    want = np.asarray(crop(Image.open(io.BytesIO(s["jpg"])).convert("RGB"))).astype(np.float32)
    torch.manual_seed(k)
    d.append(np.abs(O.decode_crop(s["jpg"], crop).permute(1, 2, 0).numpy() - want).mean())
r.check("optimized torch: training crops == open_clip's on PIL (mean abs, uint8 levels)", max(d) < 1,
        mean=float(np.mean(d)), worst=float(max(d)), images=len(d))
r.gap("JPEG decode is DCT-scaled toward the output (dct_scaling=True: 1/2 .. 1/8 IDCT), then bicubic; OpenCLIP "
      "decodes full size: most of the remaining difference (median 35.8 dB)")
r.done()
