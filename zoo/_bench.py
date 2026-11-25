"""Shared throughput harness for zoo entries: canonical loader vs forebay on the data as-is (indexed
in place, default settings) vs forebay baked for the pipeline (bake_for) + tuned for this machine
(fb.tune). Every loader must deliver the same batch to the GPU (same content and dtype as the
training step would consume); rates are samples/s in steady state (after `warm` batches), median of
alternating runs (drift hits all alike), data warm in the page cache."""
from __future__ import annotations

import json
import os
import resource
import time

import numpy as np


def rate(make, batches: int = 100, warm: int = 10) -> float:
    """samples/s of the iterator `make()` yields: batches of anything with a sample count
    (`len(first tensor)`); the iterator is closed after."""
    import torch

    it = iter(make())
    n, t0 = 0, None
    for i, b in enumerate(it):
        if i == warm:
            torch.cuda.synchronize()
            t0, n = time.perf_counter(), 0
        if i == warm + batches:
            break
        n += _count(b)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    if hasattr(it, "close"):
        it.close()
    del it, b
    import gc

    gc.collect()  # free the loader's device buffers before the next one starts (8 GB GPUs)
    torch.cuda.empty_cache()
    return n / dt


def _count(b) -> int:
    import torch

    if isinstance(b, tuple) and len(b) == 2 and isinstance(b[0], int):  # forebay (step, batch)
        b = b[1]
    vals = b.values() if isinstance(b, dict) else b
    return next(len(v) for v in vals if isinstance(v, torch.Tensor))


def best_workers(make_for, options=(4, 8, 12), batches: int = 40, warm: int = 8):
    """The canonical loader's best num_workers (one short run each): (workers, samples/s)."""
    rs = {w: rate(lambda: make_for(w), batches, warm) for w in options}
    w = max(rs, key=rs.get)
    print("  canonical num_workers sweep: " + ", ".join(f"{k}: {v:.0f}/s" for k, v in rs.items()))
    return w, rs[w]


def compare(entry: str, loaders: dict, repeats: int = 3, batches: int = 100, warm: int = 10):
    """loaders: name -> make(); prints and returns {name: median samples/s} (+ JSON line ZOOBENCH)."""
    for make in loaders.values():  # warm caches / compile once
        rate(make, max(10, batches // 5), warm)
    runs = {k: [] for k in loaders}
    for _ in range(repeats):
        for k, make in loaders.items():
            runs[k].append(rate(make, batches, warm))
    med = {k: float(np.median(v)) for k, v in runs.items()}
    base = med[next(iter(med))]
    for k, v in med.items():
        print(f"  {k:28s} {v:9.0f} samples/s  x{v / base:5.2f}  runs {np.round(runs[k]).astype(int).tolist()}")
    print(f"  peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} GB (this process)")
    print("ZOOBENCH " + json.dumps({"entry": entry, "samples_per_s": med, "runs": runs, "cpus": os.cpu_count()}))
    return med


def baked(pipe, out: str, tune: bool = True, **kw):
    """`pipe` on a bake of its data for it (bake_for into `out`, reused when present), tuned for
    this machine (fb.tune) when `tune`."""
    import forebay as fb
    from forebay.bake import bake_for, baked_pipeline

    if os.path.exists(os.path.join(out, "_forebay")):
        p = baked_pipeline(pipe, out)
    else:
        rep = bake_for(pipe, out, **kw)
        for note in rep.notes:
            print(f"  bake: {note}")
        p = rep.pipeline
    if tune:
        rep = fb.tune(p)
        print(f"  tuned: {rep.tuning}")
        p = p.tuned(rep.tuning)
    return p
