"""FBZC on Sintel: frames + flow decompressed on the GPU (nvCOMP) and on the CPU must equal PNG frames
+ shuffle-zstd flow exactly. Needs the lance-png / lance-fbzc sets (convert_flow_png.py).

    python bench/flow/check_fbzc_gpu.py [SINTEL_DIR] [batches]
"""
import json
import os
import sys

import torch

import forebay as fb

S = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/.cache/claude-scratch/datasets/flow/sintel")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
u = json.load(open(os.path.join(S, "lance-png", "units.json")))


def pipe(name, fmt, codec, dec):
    return iter(fb.Pipeline(fb.Plan(fb.Dataset(os.path.join(S, name)), batch=6))
                .image(size=(436, 1024), dct_scaling=False, staging_mb=96, format=fmt, decompress=dec,
                       clips={"frames": 2, "units": u["units"], "extra_rows": u["extra_rows"],
                              "extra": {"blob": "flow", "dtype": "float32", "shape": (436, 1024, 2),
                                        "codec": codec}})
                .to_torch("cuda:0", threads=10))


ref = pipe("lance-png", fb.ImageFormat.AUTO, fb.Codec.SHUFFLE_ZSTD, fb.Decompress.CPU)
gpu = pipe("lance-fbzc", fb.ImageFormat.FBZC, fb.Codec.FBZC, fb.Decompress.GPU)
cpu = pipe("lance-fbzc", fb.ImageFormat.FBZC, fb.Codec.FBZC, fb.Decompress.CPU)
bad = 0
for i in range(N):
    (_, r), (_, g), (_, c) = next(ref), next(gpu), next(cpu)
    for name, b in (("gpu", g), ("cpu", c)):
        for k in ("image", "flow"):
            if not torch.equal(r[k], b[k]):
                bad += 1
                print(f"batch {i}: {name} {k} differs")
print(f"FBZC GPU/CPU vs PNG: {N} batches, {bad} mismatches")
sys.exit(1 if bad else 0)
