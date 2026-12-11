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
from loadbench.loaders.flow import sintel_clips  # noqa: E402
from loadbench.loaders.flow_triton import gpu_augment_triton  # noqa: E402

S = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/.cache/claude-scratch/datasets/flow/sintel")
u = json.load(open(os.path.join(S, "lance-png", "units.json")))


def base():
    return (fb.Pipeline(fb.Plan(fb.Dataset(os.path.join(S, "lance-png")), global_batch_size=6))
            .image(dct_scaling=False, clips=sintel_clips(u, fb.Codec.SHUFFLE_ZSTD)).transform(fb.Resize((436, 1024)))
            .to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=10), image=fb.tuning.Image(staging_mb=96))))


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
