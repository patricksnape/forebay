"""Lane throughput against the machine's bandwidth rooflines, data warm in page cache.

    python bench/roofline/lanes.py WORKLOAD [--batches N] [--threads T] [--batch B] [--h2d GBPS] [--host GBPS]
        tensor   DS    tensor lane, latents (latent + text bf16)          -> % of pinned H2D
        flow     DIR   tensor lane, Sintel .flo payloads (index_table)    -> % of pinned H2D
        python   DS    python stage blobs="view" over latents (host only) -> % of host memcpy
        patches  DS    patches lane (spleen-raw), delivered float32        -> % of pinned H2D (and source GB/s)
        sintel   DIR   img1 + img2 PNG + flow                             -> samples/s (CPU-bound)

Delivered bytes: the batch's tensors (python: the blobs' bytes). CPU: process user + sys per GB.
Warm-up batches are excluded; the files are read once beforehand to put them in the page cache.
"""
import argparse
import glob
import os
import resource
import time

import forebay as fb
import torch


def warm(paths):
    n = 0
    for p in paths:
        with open(p, "rb") as f:
            while True:
                b = f.read(16 << 20)
                if not b:
                    break
                n += len(b)
    return n


def files_of(d):
    return [p for p in glob.glob(os.path.join(d, "**", "*"), recursive=True) if os.path.isfile(p)]


def cpu_s():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def nbytes(b):
    if torch.is_tensor(b):
        return b.numel() * b.element_size() if b.is_cuda else 0
    if isinstance(b, dict):
        return sum(nbytes(v) for k, v in b.items() if k not in ("row", "position"))
    if isinstance(b, (list, tuple)):
        return sum(nbytes(v) for v in b)
    return 0


def run(it, batches, warmup, size_of=nbytes, sync=True):
    t0 = c0 = None
    got = 0
    for i, (_, b) in enumerate(it):
        if i == warmup:
            if sync:
                torch.cuda.synchronize()
            t0, c0, got = time.perf_counter(), cpu_s(), 0
        got += size_of(b)
        if i == warmup + batches - 1:
            break
    if sync:
        torch.cuda.synchronize()
    dt, dc = time.perf_counter() - t0, cpu_s() - c0
    return got, dt, dc


def sintel_view(train, scratch, flow_only):
    from forebay.tools.index_files import File, index_table

    root = os.path.join(scratch, "roofline-sintel" + ("-flow" if flow_only else ""))
    rows = []
    for pas in ("clean",) if flow_only else ("clean", "final"):
        for scene in sorted(os.listdir(os.path.join(train, pas))):
            fr = sorted(glob.glob(os.path.join(train, pas, scene, "*.png")))
            for i in range(len(fr) - 1):
                rows.append({"img1": fr[i], "img2": fr[i + 1],
                             "flow": os.path.join(train, "flow", scene, os.path.basename(fr[i])[:-4] + ".flo")})
    files = {"flow": File(offset=12)} if flow_only else {"img1": File(), "img2": File(), "flow": File(offset=12)}
    if not os.path.exists(os.path.join(root, "_forebay", "rows.arrow")):
        os.makedirs(root, exist_ok=True)
        index_table(root, rows, files=files)
    paths = sorted({r[c] for r in rows for c in files})
    return root, paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workload")
    ap.add_argument("data")
    ap.add_argument("--batches", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--lookahead", type=int, default=4)
    ap.add_argument("--io-limit", type=int, default=16)
    ap.add_argument("--out", type=int, default=4, help="max_batches_out")
    ap.add_argument("--tuning", default="", help="fb.Tuning fields: io_threads=4,local_staged_mb=8 (or a JSON path)")
    ap.add_argument("--lane", default="", help="extra tensor-lane kwargs: items_in_flight=8,window=8,arena_mb=512")
    ap.add_argument("--scratch", default=os.path.expanduser("~/.cache/claude-scratch"))
    ap.add_argument("--h2d", type=float, default=13.08)
    ap.add_argument("--host", type=float, default=14.4)
    ap.add_argument("--shuffle", default="global")
    a = ap.parse_args()
    roof, what = a.h2d, "pinned H2D"
    if a.lane:
        extra = {k: int(v) for k, v in (x.split("=") for x in a.lane.split(","))}
        orig = fb.Pipeline._tensor_args

        def patched(self):
            args, kw = orig(self)
            kw.update(extra)
            return args, kw

        fb.Pipeline._tensor_args = patched
    if a.tuning.endswith(".json"):
        tun = fb.Tuning.load(a.tuning)
    else:
        conv = lambda v: (v == "true") if v in ("true", "false") else (float(v) if "." in v else int(v))  # noqa: E731
        tun = fb.Tuning(**{k: conv(v) for k, v in (x.split("=") for x in a.tuning.split(",") if x)})
    tt = dict(threads=a.threads, lookahead=a.lookahead, io_limit=a.io_limit, max_batches_out=a.out, tuning=tun)
    if a.workload == "tensor":
        warm(files_of(os.path.join(a.data, "data")))
        it = (fb.Pipeline(fb.Plan(fb.Dataset(a.data), batch=a.batch, shuffle=a.shuffle))
              .tensor("latent", "bfloat16", (16, 21, 60, 104)).tensor("text", "bfloat16", (512, 4096))
              .to_torch("cuda:0", **tt))
        got, dt, dc = run(it, a.batches, a.warmup)
    elif a.workload == "flow":
        root, paths = sintel_view(a.data, a.scratch, True)
        warm(paths)
        it = (fb.Pipeline(fb.Plan(fb.Dataset(root), batch=a.batch, shuffle=a.shuffle))
              .tensor("flow", "float32", (436, 1024, 2)).to_torch("cuda:0", **tt))
        got, dt, dc = run(it, a.batches, a.warmup)
    elif a.workload == "python":
        warm(files_of(os.path.join(a.data, "data")))
        roof, what = a.host, "host memcpy"
        sizes = lambda b: sum(int(x) for x in b["n"])  # noqa: E731
        it = (fb.Pipeline(fb.Plan(fb.Dataset(a.data), batch=a.batch, shuffle=a.shuffle))
              .python(lambda s: {"n": len(memoryview(s["latent"])) + len(memoryview(s["text"]))},
                      columns=["latent", "text"], threads=a.threads, collate=lambda xs: {"n": [x["n"] for x in xs]})
              .tuned(tun))
        got, dt, dc = run(it, a.batches, a.warmup, size_of=sizes, sync=False)
    elif a.workload == "patches":
        warm(files_of(os.path.join(a.data, "data")))
        it = fb.Pipeline(fb.Plan(fb.Dataset(a.data), batch=a.batch, shuffle=a.shuffle)).patches().to_torch("cuda:0", **tt)
        got, dt, dc = run(it, a.batches, a.warmup)
    elif a.workload == "sintel":
        root, paths = sintel_view(a.data, a.scratch, False)
        warm(paths)
        it = (fb.Pipeline(fb.Plan(fb.Dataset(root), batch=a.batch, shuffle=a.shuffle))
              .image(column="img1", size=(436, 1024), crop="none", dct_scaling=False, staging_mb=96)
              .image(column="img2", size=(436, 1024), crop="none", dct_scaling=False, staging_mb=96)
              .tensor("flow", "float32", (436, 1024, 2)).to_torch("cuda:0", **tt))
        got, dt, dc = run(it, a.batches, a.warmup)
    else:
        raise SystemExit(f"unknown workload {a.workload}")
    gbps = got / dt / 1e9
    print(f"{a.workload}: {a.batches} batches x {a.batch} in {dt:.2f} s = {a.batches * a.batch / dt:.1f} samples/s, "
          f"{gbps:.2f} GB/s delivered = {100 * gbps / roof:.0f}% of {what} ({roof:g}); "
          f"CPU {dc / dt:.2f} cores, {dc / max(got / 1e9, 1e-9):.2f} core-s/GB  [threads {a.threads}, lookahead "
          f"{a.lookahead}, io_limit {a.io_limit}, out {a.out}, lane {a.lane or '-'}, {tun}, shuffle {a.shuffle}]")


if __name__ == "__main__":
    main()
