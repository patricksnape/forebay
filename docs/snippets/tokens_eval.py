import math
import os

import numpy as np
import torch

import forebay

# A held-out shard of uint16 ids: 100_000 tokens, 97 windows of 1024.
os.makedirs("data/heldout", exist_ok=True)
rng = np.random.default_rng(1)
np.save(
    "data/heldout/000.npy",
    rng.integers(0, 50_000, size=100_000, dtype=np.uint16),
)
indexed = forebay.index.tokens("data/heldout", "data/heldout/*.npy")

torch.manual_seed(0)
model = torch.nn.Sequential(
    torch.nn.Embedding(50_000, 64), torch.nn.Linear(64, 50_000)
).cuda()

val = forebay.Plan(
    indexed.dataset,
    global_batch_size=8,
    shuffle=forebay.Shuffle.NONE,
    # the last step holds the epoch's last windows only
    last=forebay.Last.PARTIAL,
    units=forebay.TokenWindows(1024),
)
pipe = forebay.Pipeline(val, forebay.Tokens()).to_torch("cuda")
loss, targets, windows = 0.0, 0, []
with torch.no_grad():
    for step, batch in pipe.epoch(0):
        t = batch["tokens"]
        logits = model(t[:, :-1])
        loss += torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), t[:, 1:].flatten(), reduction="sum"
        ).item()
        targets += t[:, 1:].numel()
        windows += batch["window"].tolist()
perplexity = math.exp(loss / targets)
print("steps:", val.steps(0), "| last batch:", len(t))
once_each = sorted(windows) == list(range(97))
assert once_each
print("windows once each:", once_each, "| targets:", targets)
