"""CLIP on Flickr8k from its Lance release: the lance-deeplearning-recipes loader vs forebay, row for row.

Both read the dataset in order (the recipe does not shuffle). For every row, the recipe's own dataset class
gives the token ids, the attention mask and the pixels. Token ids and masks must be equal, and pixels within
one 8-bit level (OpenCV and forebay both decode with libjpeg-turbo, then resize with antialiased bilinear).
python zoo/flickr8k_clip/check.py FLICKR8K_LANCE
"""

import os
import sys

import numpy as np
import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Report  # noqa: E402

import forebay  # noqa: E402
import forebay_loader  # noqa: E402
import reference  # noqa: E402

uri = sys.argv[1]
if not os.path.exists(os.path.join(uri, "_forebay")):
    forebay.index.lance(uri, uri, blobs=["image"], columns=["image_id", "captions"])
r = Report("flickr8k_clip")
B, STEPS = 32, 30
tok = AutoTokenizer.from_pretrained(reference.Config.text_encoder_model)
ref = reference.CLIPLanceDataset(uri, max_len=reference.Config.max_len, tokenizer=tok,
                                 transforms=reference.train_augments)

rows, ids_ok, mask_ok, diffs = [], 0, 0, []
pipe = forebay_loader.pipeline(uri, tok, batch=B).to_torch("cuda:0")
for step, b in pipe.steps():
    for k, row in enumerate(b["row"]):
        img, cap = ref[row]
        rows.append(row)
        ids_ok += torch.equal(b["input_ids"][k].cpu(), cap["input_ids"])
        mask_ok += torch.equal(b["attention_mask"][k].cpu(), cap["attention_mask"])
        diffs.append(((b["image"][k].cpu() - img).abs() * 0.5 * 255).numpy().ravel())
    if step + 1 == STEPS:
        break
n = len(rows)
d = np.concatenate(diffs)
r.check("rows in the recipe's order", rows == list(range(n)), rows=n)
r.check("token ids equal (longest caption, bert-base-cased, 18 tokens)", ids_ok == n, equal=ids_ok, rows=n)
r.check("attention masks equal", mask_ok == n, equal=mask_ok, rows=n)
r.check("pixels within one level", float(d.max()) <= 1.0, mean_levels=float(d.mean()),
        p99_levels=float(np.percentile(d, 99)), max_levels=float(d.max()))
# The optimized torch loader against the recipe's dataset.
import reference_optimized as O  # noqa: E402

pick = list(range(0, len(ref), len(ref) // 256))
x, ids, mask = O.Batches(uri, tok, reference.Config.max_len, reference.Config.img_size).__getitems__(pick)
worst, same = 0.0, True
for k, row in enumerate(pick):
    img, cap = ref[row]
    worst = max(worst, float((x[k].float() / 127.5 - 1 - img).abs().max() * 127.5))
    same &= torch.equal(ids[k], cap["input_ids"]) and torch.equal(mask[k], cap["attention_mask"])
r.check("optimized torch: pixels within one level of the recipe's", worst <= 1.0, max_levels=worst, rows=len(pick))
r.check("optimized torch: token ids and masks equal", same)
r.done()
