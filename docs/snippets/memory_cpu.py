import subprocess
import sys

import torch  # (imported before measuring: torch itself is some 0.6 GB resident)

import forebay

if len(sys.argv) > 1:                       # child: one pipeline in a fresh process
    n = int(sys.argv[1])
    tuning = forebay.Tuning(read_arena_mb=float(sys.argv[2])) if len(sys.argv) > 2 else None
    plan = forebay.Plan(forebay.Dataset("data/ds"), batch=128, seed=0)
    pipe = forebay.Pipeline(plan).image(size=224).to_torch("cpu", max_batches_out=n, tuning=tuning)
    before = forebay.host.rss_bytes() >> 20
    for step, batch in pipe:
        if step == 40:
            break
    print(f"max_batches_out={n}" + (f", read_arena_mb={sys.argv[2]}" if tuning else "")
          + f": resident set +{(forebay.host.rss_bytes() >> 20) - before} MB after 41 steps", flush=True)
else:
    print(f"one batch: {128 * 3 * 224 * 224 >> 20} MB", flush=True)
    for args in (["1"], ["4"], ["16"], ["4", "256"]):
        subprocess.run([sys.executable, __file__, *args], check=True)
