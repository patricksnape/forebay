"""Pipeline.map: the flow pipeline with the GPU augmentation as .map(...) (overlapped on a side
stream, and inline) must give exactly the batches of the hand-written loop, and resume state must
follow the yielded batch. Needs the Sintel lance-png set.

    python bench/flow/check_map.py [SINTEL_DIR]
"""
import json
import os
import sys

import numpy as np
import torch

import forebay as fb

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "loadbench"))
from loadbench.loaders.flow_triton import gpu_augment_triton  # noqa: E402

S = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/.cache/claude-scratch/datasets/flow/sintel")
u = json.load(open(os.path.join(S, "lance-png", "units.json")))


def base():
    return (fb.Pipeline(fb.Plan(fb.Dataset(os.path.join(S, "lance-png")), batch=6))
            .image(size=(436, 1024), dct_scaling=False, staging_mb=96,
                   clips={"frames": 2, "units": u["units"], "extra_rows": u["extra_rows"],
                          "extra": {"blob": "flow", "dtype": "float32", "shape": (436, 1024, 2),
                                    "codec": fb.Codec.SHUFFLE_ZSTD}})
            .to_torch("cuda:0", threads=10))


def aug_fn():
    g = np.random.default_rng(0)

    def f(b):
        im = b["image"]
        a, b2, fl, valid = gpu_augment_triton(im[:, 0], im[:, 1], b["flow"], g, planar=True)
        return {"img1": a, "img2": b2, "flow": fl, "valid": valid, "position": b["position"]}
    return f


N = 30
ref = []
f = aug_fn()
for i, (_, b) in zip(range(N), base()):
    o = f(b)
    ref.append({k: v.clone() for k, v in o.items() if isinstance(v, torch.Tensor)})
for overlap in (False, True):
    p = base().map(aug_fn(), overlap=overlap)
    it = iter(p)
    bad = 0
    for i in range(N):
        step, o = next(it)
        assert step == i
        assert p.state_dict()["step"] == i + 1, p.state_dict()
        diff = [k for k in ref[i] if not torch.equal(ref[i][k], o[k])]
        if diff and bad < 6:
            print("  batch", i, "differs in", diff)
        bad += len(diff)
    print(f"map(overlap={overlap}): {N} batches, {bad} mismatching tensors vs the loop; resume state ok")
    assert bad == 0
