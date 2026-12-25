"""LlamaFactory's batches vs forebay_loader.py's and reference_optimized.py's, tensor by tensor, over the first
conversations in the order of the file.
python zoo/vlm_llamafactory/check.py DATA MODEL_DIR LLAMAFACTORY_DIR  (DATA: prepare.py's OUT)"""
import os
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from _harness import Report  # noqa: E402

import forebay  # noqa: E402
import forebay_loader as L  # noqa: E402
import reference  # noqa: E402
import reference_optimized as O  # noqa: E402

data, model, clone = sys.argv[1:4]
B, STEPS = 8, 40
reference.use(clone)
r = Report("vlm_llamafactory")
dataset, collate = reference.data(model, data, tempfile.mkdtemp())
pad = collate.tokenizer.pad_token_id
newline = collate.tokenizer.convert_tokens_to_ids("Ċ")
end = collate.tokenizer.convert_tokens_to_ids("<|im_end|>")
index = os.path.join(data, "index")
r.check("conversations", len(dataset) == len(forebay.Dataset(index)), llamafactory=len(dataset))

pipe = L.pipeline(index, B, shuffle=forebay.Shuffle.NONE).to_torch("cuda:0")
mine = (L.inputs(b, pad) for _, b in pipe.epoch(0))
fast = O.loader(O.records(index, os.path.join(data, "chat.jsonl")), B, 2, 2, pad, shuffle=False)
theirs = iter(reference.loader(dataset, collate, B, 4, 2, shuffle=False))
same = {name: dict.fromkeys(("input_ids", "attention_mask", "image_grid_thw", "position_ids", "labels"), True)
        for name in ("forebay", "optimized torch")}
off = {name: [0.0, 0.0] for name in same}
images = 0
for _ in range(STEPS):
    want = {k: v.cuda() for k, v in next(theirs).items() if isinstance(v, torch.Tensor)}
    images += len(want["image_grid_thw"])
    real = want["attention_mask"] == 1
    # LlamaFactory's assistant turns also train the newline after <|im_end|>, which no model has to say.
    after = (want["input_ids"] == newline) & (want["input_ids"].roll(1, 1) == end)
    want["labels"] = want["labels"].masked_fill(after, -100)
    for name, it in (("forebay", mine), ("optimized torch", fast)):
        got = next(it)
        ok = same[name]
        for k in ("input_ids", "attention_mask", "image_grid_thw", "labels"):
            ok[k] &= torch.equal(got[k], want[k])
        ok["position_ids"] &= torch.equal(got["position_ids"][:, real], want["position_ids"][:, real])
        # In levels of 255.
        d = (got["pixel_values"] - want["pixel_values"]).abs() * 255 * min(L.STD)
        off[name] = [max(off[name][0], float(d.max())), off[name][1] + float(d.mean()) / STEPS]
for name in same:
    for k, ok in same[name].items():
        r.check(f"{name}: {k} == LlamaFactory's", ok, conversations=B * STEPS)
    r.check(f"{name}: pixels (levels of 255)", off[name][0] < 1.5, worst=off[name][0], mean=off[name][1], images=images)
r.done()
