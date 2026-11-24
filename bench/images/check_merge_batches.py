"""Merging reads across batches changes nothing delivered: image lanes with merge_batches=1 and the
automatic group (block shuffle) give identical rows, labels and pixels, also when resumed mid-group.
python bench/images/check_merge_batches.py URI [SHUFFLE] [STEPS]"""
import sys

import torch
from forebay import _forebay as fb

uri = sys.argv[1]
shuffle = sys.argv[2] if len(sys.argv) > 2 else "block:64,16"
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 24


def run(merge, start=0, n=steps):
    lane = fb.ImageLane(uri, 64, shuffle=shuffle, start_step=start, threads=4, merge_batches=merge)
    out = []
    for _ in range(n):
        step, img, labels, positions, rest = lane.next()
        out.append((step, list(rest[0]), list(labels), torch.from_dlpack(img).clone()))
    return out, lane.read_plan(steps)


a, pa = run(1)
b, pb = run(0)
print(f"{shuffle}: merge window {pb['window']} batches; predicted GETs {pa['gets']} -> {pb['gets']}")
for (sa, ra, la, ia), (sb, rb, lb, ib) in zip(a, b):
    assert (sa, ra, la) == (sb, rb, lb), f"step {sa}: rows differ"
    assert torch.equal(ia, ib), f"step {sa}: pixels differ"
c, _ = run(0, start=5, n=6)
for (sc, rc, lc, ic) in c:
    sa, ra, la, ia = a[sc]
    assert (rc, lc) == (ra, la) and torch.equal(ic, ia), f"resumed step {sc} differs"
print(f"{steps} steps identical (rows, labels, pixels), resume at step 5 identical")
