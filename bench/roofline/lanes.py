"""Lane throughput against the machine's bandwidth rooflines, data warm in page cache.

    python bench/roofline/lanes.py WORKLOAD [--batches N] [--threads T] [--batch B] [--h2d GBPS] [--host GBPS]
        tensor   DS    tensor lane, latents (latent + text bf16)          -> % of pinned H2D
        flow     DIR   tensor lane, Sintel .flo payloads (index_table)    -> % of pinned H2D
        python   DS    python stage blobs=fb.Blobs.VIEW over latents (host only) -> % of host memcpy
        patches  DS    patches lane (spleen-raw), delivered float32        -> % of pinned H2D (and source GB/s)
        sintel   DIR   img1 + img2 PNG + flow                             -> samples/s (CPU-bound)
        sintel-fbzc DIR  the same view primed once to FBZC images (--decompress gpu|cpu)
        roof     DIR   this machine's ceilings: pinned H2D (torch), page cache -> L3-sized buffer
                       (what streaming lanes can reach) and -> cold memory (what lanes that hand whole
                       blobs to Python can reach), over the files under DIR (warm), 1-8 threads

The python stage's ceiling is page cache -> cold memory (DRAM-bound: ~3 passes per byte), not
memcpy: on the dev box 8.4 GB/s cold vs 16.7 into an 8 MiB ring.

Delivered bytes: the batch's tensors (python: the blobs' bytes). CPU: process user + sys per GB.
Warm-up batches are excluded; the files are read once beforehand to put them in the page cache.
"""
import argparse
import glob
import os
import sys
import resource
import time

import forebay as fb
import torch


# Every dataset this harness (and the SPDL comparison) reads: the ones not being measured are
# dropped from the page cache before a run, so the measured one stays resident.
HARNESS_DATA = [os.path.expanduser("~/.cache/claude-scratch/" + d) for d in (
    "datasets/latents", "datasets/flow/sintel", "datasets/medical", "datasets/in500", "datasets/k400",
    "primed", "roofline-sintel-fbzc")]
RESIDENT = [None]


def warm(paths):
    """Make exactly `paths` resident (resources.make_resident); the share goes into the record."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from resources import make_resident

    RESIDENT[0] = make_resident(list(paths), HARNESS_DATA)
    return RESIDENT[0]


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

    root = os.path.join(scratch, "roofline-sintel" + ("-flow" if flow_only else ""))
    rows = []
    for pas in ("clean",) if flow_only else ("clean", "final"):
        for scene in sorted(os.listdir(os.path.join(train, pas))):
            fr = sorted(glob.glob(os.path.join(train, pas, scene, "*.png")))
            for i in range(len(fr) - 1):
                rows.append({"img1": fr[i], "img2": fr[i + 1],
                             "flow": os.path.join(train, "flow", scene, os.path.basename(fr[i])[:-4] + ".flo")})
    files = {"flow": fb.index.File(offset=12)} if flow_only else {"img1": fb.index.File(), "img2": fb.index.File(), "flow": fb.index.File(offset=12)}
    if not os.path.exists(os.path.join(root, "_forebay", "rows.arrow")):
        os.makedirs(root, exist_ok=True)
        fb.index.table(root, rows, file_columns=files)
    paths = sorted({r[c] for r in rows for c in files})
    return root, paths


def roof(data, threads=(1, 2, 4, 6, 8)):
    import threading

    import numpy as np

    paths = files_of(data)
    warm(paths)
    fds = [os.open(p, os.O_RDONLY) for p in paths]
    ch = 4 << 20
    jobs = [(fd, off) for fd in fds for off in range(0, os.fstat(fd).st_size - ch, ch)]
    if not jobs:
        raise SystemExit("roof: no files of >= 4 MiB under " + data)
    out = {}
    for region_mb, what in ((8, "L3-sized ring (streaming lanes)"), (512, "cold memory (whole blobs: python stage)")):
        best = 0.0
        for nt in threads:
            buf = np.ones(region_mb << 20, np.uint8)
            mv, slots, idx, lock = memoryview(buf), (region_mb << 20) // ch, [0], threading.Lock()

            def w():
                while True:
                    with lock:
                        k = idx[0]
                        idx[0] += 1
                    if k >= len(jobs):
                        return
                    fd, off = jobs[k]
                    s = (k % slots) * ch
                    os.preadv(fd, [mv[s:s + ch]], off)

            t0 = time.perf_counter()
            th = [threading.Thread(target=w) for _ in range(nt)]
            [x.start() for x in th]
            [x.join() for x in th]
            g = len(jobs) * ch / (time.perf_counter() - t0) / 1e9
            best = max(best, g)
            print(f"page cache -> {what}: {nt} threads {g:.2f} GB/s")
        print(f"  best {best:.2f} GB/s")
        out["ring_gbps" if region_mb == 8 else "cold_gbps"] = best
    src = torch.empty(256 << 20, dtype=torch.uint8).pin_memory()
    dst = torch.empty_like(src, device="cuda:0")
    for _ in range(3):
        dst.copy_(src, non_blocking=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        dst.copy_(src, non_blocking=True)
    torch.cuda.synchronize()
    out["h2d_gbps"] = 10 * src.numel() / (time.perf_counter() - t0) / 1e9
    print(f"pinned H2D: {out['h2d_gbps']:.2f} GB/s")
    return out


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
    ap.add_argument("--json", action="store_true", help="also print one JSON record (RESULT {...})")
    ap.add_argument("--tuning", default="", help="a saved fb.Tuning (JSON path) to start from")
    ap.add_argument("--knob", action="append", default=[], metavar="SECTION.FIELD=VALUE",
                    help="one fb.Tuning knob (repeat), e.g. io.io_threads=4 or image.staging_mb=96")
    ap.add_argument("--lane", default="", help="extra tensor-lane kwargs: items_in_flight=8,window=8,arena_mb=512")
    ap.add_argument("--scratch", default=os.path.expanduser("~/.cache/claude-scratch"))
    ap.add_argument("--h2d", type=float, default=13.08)
    ap.add_argument("--host", type=float, default=8.4, help="page cache -> cold memory GB/s (roof)")
    ap.add_argument("--shuffle", default="global", choices=["global", "none"])
    ap.add_argument("--decompress", default="auto", help="sintel-fbzc: gpu (nvCOMP) / cpu / auto")
    ap.add_argument("--chunk-kb", type=int, default=8, help="sintel-fbzc: FBZC frame size of the primed dataset")
    a = ap.parse_args()
    if a.workload == "roof":
        r = roof(a.data)
        if a.json:
            import json

            print("RESULT " + json.dumps(r))
        return
    roof_gbps, what = a.h2d, "pinned H2D"
    if a.lane:
        extra = {k: int(v) for k, v in (x.split("=") for x in a.lane.split(","))}
        orig = fb.Pipeline._tensor_args

        def patched(self):
            args, kw = orig(self)
            kw.update(extra)
            return args, kw

        fb.Pipeline._tensor_args = patched
    a.shuffle = {"global": fb.Shuffle.GLOBAL, "none": fb.Shuffle.NONE}[a.shuffle]
    tun = fb.Tuning.load(a.tuning) if a.tuning else fb.Tuning()
    conv = lambda v: (v == "true") if v in ("true", "false") else (float(v) if "." in v else int(v))  # noqa: E731
    for knob, v in [("loader.threads", a.threads), ("loader.lookahead", a.lookahead), ("io.io_limit", a.io_limit),
                    ("loader.max_batches_out", a.out)] + [(k, conv(v)) for k, v in (x.split("=", 1) for x in a.knob)]:
        tun = tun.with_knob(knob, v)
    tt = dict(tuning=tun)
    if a.workload == "tensor":
        warm(files_of(os.path.join(a.data, "data")))
        it = (fb.Pipeline(fb.Plan(fb.Dataset(a.data), global_batch_size=a.batch, shuffle=a.shuffle), fb.Tensor("latent", dtype=fb.DType.BFLOAT16, shape=(16, 21, 60, 104)), fb.Tensor("text", dtype=fb.DType.BFLOAT16, shape=(512, 4096)))
              .to_torch("cuda:0", **tt))
        got, dt, dc = run(it, a.batches, a.warmup)
    elif a.workload == "flow":
        root, paths = sintel_view(a.data, a.scratch, True)
        warm(paths)
        it = (fb.Pipeline(fb.Plan(fb.Dataset(root), global_batch_size=a.batch, shuffle=a.shuffle), fb.Tensor("flow", dtype=fb.DType.FLOAT32, shape=(436, 1024, 2))).to_torch("cuda:0", **tt))
        got, dt, dc = run(it, a.batches, a.warmup)
    elif a.workload == "python":
        warm(files_of(os.path.join(a.data, "data")))
        roof_gbps, what = a.host, "page cache -> cold memory"
        sizes = lambda b: sum(int(x) for x in b["n"])  # noqa: E731
        it = (fb.Pipeline(fb.Plan(fb.Dataset(a.data), global_batch_size=a.batch, shuffle=a.shuffle), fb.Python(lambda s: {"n": len(memoryview(s["latent"])) + len(memoryview(s["text"]))},
                      columns=["latent", "text"], collate=lambda xs: {"n": [x["n"] for x in xs]}))
              .tuned(tun.with_knob("python.threads", a.threads)))
        got, dt, dc = run(it, a.batches, a.warmup, size_of=sizes, sync=False)
    elif a.workload == "patches":
        warm(files_of(os.path.join(a.data, "data")))
        boxes = fb.Boxes(centre=fb.Foreground("label", fraction=0.5))
        it = fb.Pipeline(fb.Plan(fb.Dataset(a.data), global_batch_size=a.batch, shuffle=a.shuffle, units=boxes),
                         fb.Tensor("image", role=fb.Role.IMAGE), fb.Tensor("label", role=fb.Role.MASK, belongs_to="image")).to_torch("cuda:0", **tt)
        got, dt, dc = run(it, a.batches, a.warmup)
    elif a.workload in ("sintel", "sintel-fbzc"):
        root, paths = sintel_view(a.data, a.scratch, False)
        fmt: dict = {}
        tt = dict(tuning=tun.with_knob("image.staging_mb", 96))
        if a.workload == "sintel-fbzc":
            primed = os.path.join(a.scratch, "roofline-sintel-fbzc" + ("" if a.chunk_kb == 8 else f"-{a.chunk_kb}k"))
            if not os.path.isdir(os.path.join(primed, "_forebay")):
                spec = fb.writer.Image(fb.Codec.FBZC, chunk_kb=a.chunk_kb)
                print(fb.prime(fb.Dataset(root), primed, transcode={"img1": spec, "img2": spec}).text())
            root, paths = primed, files_of(os.path.join(primed, "data"))   # (the primed media: data/*.arrow)
            fmt.update(format=fb.ImageFormat.FBZC, decompress=a.decompress)
        warm(paths)
        it = (fb.Pipeline(fb.Plan(fb.Dataset(root), global_batch_size=a.batch, shuffle=a.shuffle), fb.Image(column="img1", dct_scaling=False, **fmt), fb.Image(column="img2", dct_scaling=False, **fmt), fb.Tensor("flow", dtype=fb.DType.FLOAT32, shape=(436, 1024, 2)))
              .transform(fb.Resize((436, 1024)), columns=["img1", "img2"]).to_torch("cuda:0", **tt))
        got, dt, dc = run(it, a.batches, a.warmup)
    else:
        raise SystemExit(f"unknown workload {a.workload}")
    gbps = got / dt / 1e9
    print(f"{a.workload}: {a.batches} batches x {a.batch} in {dt:.2f} s = {a.batches * a.batch / dt:.1f} samples/s, "
          f"{gbps:.2f} GB/s delivered = {100 * gbps / roof_gbps:.0f}% of {what} ({roof_gbps:g}); "
          f"CPU {dc / dt:.2f} cores, {dc / max(got / 1e9, 1e-9):.2f} core-s/GB  [threads {a.threads}, lookahead "
          f"{a.lookahead}, io_limit {a.io_limit}, out {a.out}, lane {a.lane or '-'}, {tun}, shuffle {a.shuffle}]")
    if a.json:
        import json

        print("RESULT " + json.dumps({"samples_s": a.batches * a.batch / dt, "gbps": gbps, "roof_pct": 100 * gbps / roof_gbps,
                                      "cpu_cores": dc / dt, "core_s_per_gb": dc / max(got / 1e9, 1e-9),
                                      "resident": RESIDENT[0]}))


if __name__ == "__main__":
    main()
