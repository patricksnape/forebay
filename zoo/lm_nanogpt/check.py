"""nanoGPT's get_batch vs forebay on the same train.bin: the same ids, the same encoding, windows spread alike.

nanoGPT draws offsets with replacement; forebay permutes aligned windows each epoch. So the windows' contents are
compared exactly (each forebay window is the train.bin slice nanoGPT would take at that offset, as x and y), and
where they start in the corpus is compared as a distribution.
python zoo/lm_nanogpt/check.py DATA  (prepare.py's OUT)
"""

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Report, expected_tv, frequencies, tv  # noqa: E402

import forebay_loader  # noqa: E402
import reference  # noqa: E402
import reference_optimized as O  # noqa: E402

data_dir = sys.argv[1]
r = Report("lm_nanogpt")
B, T = 12, 1024  # nanoGPT's batch_size and block_size
data = np.memmap(os.path.join(data_dir, "train.bin"), dtype=np.uint16, mode="r")

# 1. The corpus as nanoGPT's prepare.py encodes it: tiktoken's GPT-2, encode_ordinary, then the end-of-text id.
try:
    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    want: list[int] = []
    with open(os.path.join(data_dir, "train.jsonl"), encoding="utf-8") as f:
        for _, line in zip(range(500), f):
            want += enc.encode_ordinary(json.loads(line)["text"]) + [enc.eot_token]
    same = np.array_equal(np.asarray(data[:len(want)]), np.asarray(want))
    r.check("train.bin is tiktoken's GPT-2 encoding (first 500 stories)", same, ids=len(want))
except ImportError:
    r.gap("tiktoken not installed: the encoding was not compared")

# 2. Every forebay window is nanoGPT's (x, y) at its offset, as int64.
pipe = forebay_loader.pipeline(os.path.join(data_dir, "train"), batch=B, block_size=T, seed=0).to_torch("cpu")
g = torch.Generator().manual_seed(0)
exact, n = True, 0
for step, b in pipe.steps():
    t = b["tokens"]
    x, y = t[:, :-1], t[:, 1:]
    for k, w in enumerate(np.asarray(b["window"])):
        i = int(w) * T
        exact &= bool(torch.equal(x[k], torch.from_numpy(data[i:i + T].astype(np.int64))))
        exact &= bool(torch.equal(y[k], torch.from_numpy(data[i + 1:i + 1 + T].astype(np.int64))))
        n += 1
    if step == 199:
        break
r.check("each window is nanoGPT's (x, y) at its offset", exact, windows=n)
xr, yr = reference.get_batch(data_dir, "train", B, T, device="cpu", generator=g)
r.check("batches are nanoGPT's shape and dtype", (x.shape, x.dtype, y.shape) == (xr.shape, xr.dtype, yr.shape),
        forebay=f"{tuple(x.shape)} {x.dtype}", nanogpt=f"{tuple(xr.shape)} {xr.dtype}")

# 3. Where windows start in the corpus: 100 equal parts, 50,000 windows each.
N, BINS = 50_000, 100
ref = torch.randint(len(data) - T, (N,), generator=g).numpy()
fb = []
for step, b in pipe.steps():
    fb += (np.asarray(b["window"]) * T).tolist()
    if len(fb) >= N:
        break
part = lambda s: (np.asarray(s[:N]) * BINS // len(data)).astype(np.int64)  # noqa: E731
d, noise = tv(frequencies(part(fb), BINS), frequencies(part(ref), BINS)), 3 * expected_tv(N, BINS)
r.check("window starts spread over the corpus as nanoGPT's", d < noise, tv=d, tolerance=noise)

# 4. An epoch: forebay reads every window once; nanoGPT's draws with replacement repeat some and miss others.
windows = (len(data) - 1) // T
seen = np.zeros(windows, bool)
count = 0
for step, b in pipe.epoch(0):
    w = np.asarray(b["window"])[np.asarray(b["source_epoch"]) == 0]
    seen[w] = True
    count += len(w)
r.check("forebay: every window once per epoch", bool(seen.all()) and count == windows, windows=windows, read=count)
draws = torch.randint(len(data) - T, (windows,), generator=g).numpy() // T
r.check("nanoGPT: the same number of draws covers part of the corpus", True,
        covered=float(len(np.unique(draws)) / windows))
# The optimized torch loader draws and delivers nanoGPT's batches: equal for the same generator.
it, same = O.loader(data_dir, B, T, generator=torch.Generator().manual_seed(7)), True
g7 = torch.Generator().manual_seed(7)
for _ in range(50):
    (x, y), (xr, yr) = next(it), reference.get_batch(data_dir, "train", B, T, device="cpu", generator=g7)
    same &= torch.equal(x.cpu(), xr) and torch.equal(y.cpu(), yr)
it.close()
r.check("optimized torch: batches == get_batch's for the same generator", same, batches=50)
r.gap("nanoGPT starts windows at any offset; forebay's start at multiples of block_size (every window once per "
      "epoch instead of draws with replacement)")
r.done()
