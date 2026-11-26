"""Shared throughput harness for zoo entries: canonical loader vs forebay on the data as-is (indexed
in place, default settings) vs forebay baked for the pipeline (bake_for) + tuned for this machine
(fb.tune). Every loader must deliver the same batch to the GPU (same content and dtype as the
training step would consume); rates are samples/s in steady state (after `warm` batches), median of
alternating runs (drift hits all alike), data warm in the page cache."""
from __future__ import annotations

import gc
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
        _check(b)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    if hasattr(it, "close"):
        it.close()
    del it, b
    import gc

    gc.collect()  # free the loader's device buffers before the next one starts (8 GB GPUs)
    torch.cuda.empty_cache()
    return n / dt


def _check(b):
    """A loader that fails items must not post a rate (forebay substitutes failed items)."""
    if isinstance(b, tuple) and len(b) == 2 and isinstance(b[0], int):
        b = b[1]
    f = b.get("failures", 0) if isinstance(b, dict) else 0
    if f:
        raise RuntimeError(f"bench: {f} failed items in a batch: the loader is broken, no rate")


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
    if p._bake_plan is not None:
        from forebay.bake import describe_bake_plan

        print("  bake " + describe_bake_plan(p._bake_plan))
    if tune:
        rep = fb.tune(p)
        print(f"  tuned: {rep.tuning}")
        p = p.tuned(rep.tuning)
    return p


def profile(entry: str, name: str, pipe, batches: int = 60, warm: int = 8, out_dir: str | None = None):
    """Run `pipe` for `batches` under forebay.trace and report where the time goes: the consumer's
    wait on the loader, the top spans by total time (per thread kind), and explain()'s findings.
    The trace (Chrome JSON, ui.perfetto.dev) is kept in out_dir."""
    import collections

    import torch

    import forebay as fb

    out_dir = out_dir or os.path.join(os.path.expanduser("~"), ".cache", "claude-scratch", "traces")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{entry}-{name.split()[0]}-{name.split()[1] if len(name.split()) > 1 else ''}.json")
    p = pipe.to_torch(f"cuda:{pipe._device}") if hasattr(pipe, "to_torch") else pipe
    it = iter(p)
    for i, _ in enumerate(it):
        if i == warm:
            break
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with fb.trace(path):
        n = 0
        for i, (_, b) in enumerate(it):
            n += _count(b)
            if i + 1 == batches:
                break
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    try:
        findings = p.explain(print_report=False)
    except Exception as e:  # (the trace summary is still useful)
        findings = [f"explain failed: {type(e).__name__}: {e}"]
    it.close()
    ev = json.load(open(path))
    ev = ev["traceEvents"] if isinstance(ev, dict) else ev
    tot = collections.Counter()
    cnt = collections.Counter()
    for e in ev:
        if e.get("ph") == "X":
            tot[e["name"]] += e.get("dur", 0) / 1e6
            cnt[e["name"]] += 1
    wait = tot.get("python.wait", 0.0)
    print(f"  profile {name}: {n / dt:.0f} samples/s traced; consumer waited {100 * wait / dt:.0f}% of {dt:.1f} s")
    for k, v in tot.most_common(8):
        print(f"    {k:28s} {v:8.2f} s total  {cnt[k]:7d} spans  {1e3 * v / max(cnt[k], 1):7.2f} ms each")
    if isinstance(findings, dict):
        for line in (findings.get("summary") or [])[:6] if isinstance(findings.get("summary"), list) else \
                [findings.get("summary")] if findings.get("summary") else []:
            print(f"    explain summary: {line}")
        for f in findings.get("findings", [])[:5]:
            print(f"    explain: [{f.get('kind', '')}] {f.get('title', '')} -- {f.get('why', '')} => {f.get('do', '')}"
                  f" (gain {f.get('gain', 0):.2f})")
    else:
        for f in (findings or [])[:4]:
            print(f"    explain: {f}")
    print(f"    trace: {path}")
    gc.collect()
    torch.cuda.empty_cache()
    return tot, findings


def source_paths(uri, column="image"):
    """Each row's source file of an index_table dataset (manifest object keys: relative to the
    dataset, or to the root), for canonical loaders that read the same files."""
    import pyarrow.ipc as ipc

    from forebay.tools._manifest import read_rows

    rows = read_rows(os.path.join(uri, "_forebay"), None)
    objs = ipc.open_file(os.path.join(uri, "_forebay", "objects.arrow")).read_all()
    keys = objs.column(objs.column_names[0]).to_pylist()
    out = []
    for o in rows.column(f"{column}.object").to_numpy():
        p = keys[int(o)]
        if not os.path.isabs(p):
            p = os.path.join(uri, p) if os.path.exists(os.path.join(uri, p)) else "/" + p
        out.append(p)
    return out


def warm(*dirs, max_share: float = 0.4):
    """Read `dirs` into the page cache so every loader in compare() starts equally warm (whatever
    ran before evicted them: RAFT's as-is rate read 179 vs 547 /s with its flow files 59% vs fully
    cached). Skipped (and said so) when the data would not fit in `max_share` of available RAM."""
    import subprocess

    size = sum(os.path.getsize(os.path.join(r, f)) for d in dirs for r, _, fs in os.walk(d) for f in fs)
    avail = int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) * 1024
    if size > max_share * avail:
        print(f"  warm: {size / 1e9:.1f} GB does not fit in {max_share:.0%} of {avail / 1e9:.1f} GB available: "
              "loaders read partly from disk")
        return False
    for d in dirs:
        subprocess.run(f"find {d!r} -type f -print0 | xargs -0 -P 8 -n 64 cat > /dev/null", shell=True, check=True)
    print(f"  warm: {size / 1e9:.1f} GB in the page cache")
    return True
