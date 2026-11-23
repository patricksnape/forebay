"""Run one loader configuration and append the result as a JSON line.

    python -m loadbench.run <module>.<loader> --cfg '{...}' [--batches N] [--warmup N] [--step-ms X]
        [--trace run.json]
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import sys
import time

from .measure import consume


def evict(root: str):
    """posix_fadvise(DONTNEED) every file under `root` (clean pages leave the page cache; no root)."""
    paths = [root] if os.path.isfile(root) else [os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs]
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("loader", help="module.function under loadbench.loaders, e.g. images.torch_folder")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--batches", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--step-ms", type=float, default=0.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--trace", help="write a forebay trace (Chrome trace JSON, ui.perfetto.dev) here")
    ap.add_argument("--evict", nargs="*", default=[],
                    help="files/dirs to drop from the page cache first (cold local disk)")
    ap.add_argument("--out", default=os.environ.get(
        "LOADBENCH_OUT", os.path.expanduser("~/.cache/claude-scratch/loadbench/results.jsonl")))
    a = ap.parse_args()
    mod, fn = a.loader.rsplit(".", 1)
    module = importlib.import_module(f"loadbench.loaders.{mod}")
    make = getattr(module, fn)
    cfg = json.loads(a.cfg)
    for root in a.evict:
        evict(root)
    import contextlib
    if a.trace:
        import forebay
        tracing = forebay.trace(a.trace)
    else:
        tracing = contextlib.nullcontext()
    with tracing:
        res = consume(lambda: make(**cfg), warmup=a.warmup, batches=a.batches, step_ms=a.step_ms)
    rec = {"loader": a.loader, "cfg": cfg, "tag": a.tag, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "python": sys.version.split()[0], "host": platform.node(), **res}
    if hasattr(module, "after"):
        module.after(rec)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    keys = ["samples_per_s", "cpu_cores", "cpu_ms_per_sample", "pss_peak_gb", "wait_ms_p50", "wait_ms_p99",
            "first_batch_s", "gpu_util_mean", "dec_util_mean"]
    print(a.loader, a.tag, " ".join(f"{k}={rec[k]:.3g}" if isinstance(rec[k], float) else f"{k}={rec[k]}"
                                    for k in keys))
    sys.stdout.flush()
    if os.environ.get("NVTX_INJECTION64_PATH"):
        # Under Nsight Systems: os._exit skips CUPTI's exit-time flush, losing every CUDA kernel and
        # memcpy record (NVTX ranges survive). Stop the profiler first so the buffers are written.
        try:
            import torch
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        except Exception:
            pass
    os._exit(0)  # don't wait on loader worker teardown


if __name__ == "__main__":
    main()
