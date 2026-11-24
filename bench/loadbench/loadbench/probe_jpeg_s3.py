"""Probe: S3 JPEG frame clips with IO scheduler stats (python -m loadbench.probe_jpeg_s3 LOOKAHEAD IO_LIMIT)."""
import os, sys, time
import numpy as np
import forebay as fb
from loadbench.loaders import tracking as T

la, il = int(sys.argv[1]), int(sys.argv[2])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 600
uri = sys.argv[4] if len(sys.argv) > 4 else "s3://bench/w7/lance-jpeg"
meta = os.path.expanduser("~/.cache/claude-scratch/datasets/body/w7")
gen = T.forebay_jpeg(uri, meta, batch=4, frames=32, threads=10, endpoint="http://localhost:9000" if uri.startswith("s3") else None,
                     lookahead=la, io_limit=il)
t = None
for i, _ in enumerate(gen):
    if i == 5:
        t = time.perf_counter()
    if i == N + 5:
        break
print(f"{uri} lookahead {la} io_limit {il}: {N * 4 / (time.perf_counter() - t):.0f} clips/s")
fr = gen.gi_frame.f_locals
st = fr["pipe"]._state["stats"]
print(st["lanes"][0].io_stats())
print({k: v for k, v in st["lanes"][0].counters().items() if k in ("images", "staging_full")})
