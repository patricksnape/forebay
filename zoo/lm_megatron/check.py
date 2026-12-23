"""Megatron-Core's GPTDataset vs forebay on the same .bin / .idx: what an epoch reads, and each sample's position
ids and loss mask as Megatron computes them.

Megatron shuffles the documents before it cuts samples; forebay cuts windows from the stream as stored and
shuffles the windows. So the samples differ, and the check compares what does not depend on that: an epoch reads
every id of the corpus once in both, and for every forebay window, Megatron's own `_get_ltor_masks_and_position_ids`
gives the position ids and loss mask forebay delivers.
python zoo/lm_megatron/check.py DATA  (zoo/lm_nanogpt/prepare.py's OUT)
"""

import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Report, tv  # noqa: E402

import forebay_loader  # noqa: E402
import reference  # noqa: E402

data_dir = sys.argv[1]
r = Report("lm_megatron")
SEQ = 1024
prefix = os.path.join(data_dir, "train", "00000")
corpus = np.memmap(prefix + ".bin", dtype=np.uint16, mode="r")
windows = (len(corpus) - 1) // SEQ

# 1. Position ids and loss mask: forebay's equal Megatron's function on forebay's own inputs.
pipe = forebay_loader.pipeline(os.path.join(data_dir, "train"), batch=8, seq=SEQ).to_torch("cpu")
same_pos, same_loss, n, resets = True, True, 0, 0
for step, b in pipe.steps():
    mb = forebay_loader.megatron_batch(b)
    for k in range(len(mb["tokens"])):
        _, loss, pos = reference._get_ltor_masks_and_position_ids(
            mb["tokens"][k].long(), reference.EOD, reset_position_ids=True, reset_attention_mask=True,
            eod_mask_loss=True, create_attention_mask=False)
        same_pos &= bool(torch.equal(pos, mb["position_ids"][k].long()))
        same_loss &= bool(torch.equal(loss, mb["loss_mask"][k]))
        resets += int((mb["position_ids"][k] == 0).sum()) - 1
        n += 1
    if step == 199:
        break
r.check("position ids equal Megatron's (reset after each end-of-document id)", same_pos, windows=n, resets=resets)
r.check("loss mask equals Megatron's eod_mask_loss", same_loss, windows=n)

# 2. An epoch reads the corpus once: the ids' counts over an epoch equal the corpus's, in both.
corpus_counts = np.bincount(np.asarray(corpus[:windows * SEQ]), minlength=50257).astype(float)
fb_counts = np.zeros(50257)
for step, b in pipe.epoch(0):
    t = b["tokens"].numpy()[np.asarray(b["source_epoch"]) == 0]
    fb_counts += np.bincount(t[:, :-1].ravel(), minlength=50257)
with tempfile.TemporaryDirectory() as cache:
    ds = reference.dataset(prefix, SEQ, windows, cache)
    mg_counts = np.zeros(50257)
    loader = torch.utils.data.DataLoader(ds, batch_size=64, num_workers=6)
    seen = 0
    for mb in loader:
        mg_counts += np.bincount(mb["tokens"].numpy().ravel(), minlength=50257)
        seen += len(mb["tokens"])
        if seen >= windows:
            break
for name, c in (("forebay", fb_counts), ("Megatron", mg_counts)):
    d = tv(c, corpus_counts)
    r.check(f"{name}: an epoch's ids are the corpus's", d < 1e-3, tv=d, ids=int(c.sum()))
# The optimized torch loader against GPTDataset's own samples.
import reference_optimized as O  # noqa: E402

with tempfile.TemporaryDirectory() as cache:
    ds = reference.dataset(prefix, SEQ, windows, cache)
    got = O.finish(O.Batches(ds).__getitems__(list(range(400))), reference.EOD, ds._pad_token_id)
    same = all(torch.equal(got[k][i], v) and got[k].dtype == v.dtype for i in range(400) for k, v in ds[i].items())
r.check("optimized torch: every array == GPTDataset's", same, samples=400, keys=",".join(got))
r.gap("Megatron shuffles the documents before cutting samples, so a sample's documents differ each epoch; forebay "
      "cuts windows from the stream as stored and shuffles the windows (documents keep their neighbours)")
r.done()
