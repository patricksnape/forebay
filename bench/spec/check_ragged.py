"""Ragged tensor columns: rows with 0..10 boxes (4 float32 each) in one .bin, read as
fb.Tensor("boxes", dtype=fb.DType.FLOAT32, shape=(None, 4), pad=10): values exact up to each row's length, zeros
after, boxes_len right; classic and window plans; an over-long item fails (zeros, counted).
python bench/spec/check_ragged.py SCRATCH"""
import os
import shutil
import sys

import numpy as np
import torch
import forebay as fb

scratch = sys.argv[1]
root = os.path.join(scratch, "ragged")
shutil.rmtree(root, ignore_errors=True)
os.makedirs(root)
rng = np.random.default_rng(0)
n = 500
counts = rng.integers(0, 11, n)
counts[7] = 12  # too long for max_len 10: the item fails
boxes = [rng.standard_normal((c, 4)).astype(np.float32) for c in counts]
offs = np.concatenate([[0], np.cumsum([b.nbytes for b in boxes])])
with open(os.path.join(root, "boxes.bin"), "wb") as f:
    for b in boxes:
        f.write(b.tobytes())
fb.index.table(root, {"boxes": [(os.path.join(root, "boxes.bin"), int(offs[i]), int(boxes[i].nbytes)) for i in range(n)],
                   "id": list(range(n))}, file_columns={"boxes": fb.index.File()})
for name, plan in (("classic", {}), ("window", {"window": fb.StorageWindow(reuse=1, pool_mb=4, block_mb=1)})):
    p = (fb.Pipeline(fb.Plan(fb.Dataset(root), global_batch_size=20, shuffle=fb.Shuffle.NONE if not plan else fb.Shuffle.GLOBAL, **plan),
                     fb.Tensor("boxes", dtype=fb.DType.FLOAT32, shape=(None, 4), pad=10)).to_torch("cuda:0"))
    seen = fails = 0
    for i, (_, b) in enumerate(p.steps()):
        x = b["boxes"].cpu().numpy()
        for j, r in enumerate(b["row"]):
            c = int(b["boxes_len"][j])
            assert c == counts[r], (r, c, counts[r])
            if counts[r] > 10:
                assert not x[j].any()
                continue
            assert np.array_equal(x[j, :c], boxes[r]) and not x[j, c:].any(), f"row {r} differs"
            seen += 1
        fails += int(b["failures"])
        if i == 24:
            break
    print(f"{name}: {seen} ragged items exact (padded with zeros), boxes_len right; failures {fails}")
shutil.rmtree(root)
print("ok")
