"""Loader-alone sweep (no trainer): forebay as-is / baked over decode threads and JPEG decode backend, on the
contention benchmark's input (RandomResizedCrop + flip at --res, batch --batch, fp16 normalised on the GPU).

  python bench/train/loader_sweep.py --index IN500_INDEX --baked IN500_BAKE --threads 6,12,16,24 --reps 2

Configs run interleaved per repeat (noise shows as rep-to-rep spread). One JSON line per run: LOADERSWEEP {...}."""
import argparse
import contextlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import contention as C  # noqa: E402
import _bench  # noqa: E402 (via contention's sys.path)


def make(index, baked, batch, res, threads, jpeg, num_classes=1000):
    import forebay as fb
    import torch

    p = fb.Pipeline(fb.Plan(fb.Dataset(index), batch=batch, seed=0)).image(size=res, scale=(0.08, 1.0), jpeg=jpeg)
    if baked:
        from forebay.bake import baked_pipeline

        p = baked_pipeline(p, baked, block_reads=False)   # (item reads from the page cache; no per-config measuring)
    mean = torch.tensor(C.MEAN, device="cuda").view(1, 3, 1, 1).half() * 255
    std = torch.tensor(C.STD, device="cuda").view(1, 3, 1, 1).half() * 255
    tp = p.to_torch("cuda:0", threads=threads)

    def gen():
        it = iter(tp)
        try:
            for _, b in it:
                yield C.to_model_input(b["image"], mean, std), b["label"].long() % num_classes
        finally:
            it.close()
    return gen()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--baked")
    ap.add_argument("--res", type=int, default=160)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--threads", default="6,12,16,24")
    ap.add_argument("--gpu-jpeg-threads", default="6,16", help="as-is with jpeg='gpu' (nvJPEG) at these threads")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--trace", help="directory: record a forebay trace (Chrome JSON) of each config's timed batches")
    a = ap.parse_args()
    import torch

    configs = [("as-is", None, t, "cpu") for t in map(int, a.threads.split(","))]
    if a.baked:
        configs += [("baked", a.baked, t, "cpu") for t in map(int, a.threads.split(","))]
    configs += [("as-is", None, t, "gpu") for t in map(int, a.gpu_jpeg_threads.split(",")) if t]
    for rep in range(a.reps):
        for name, baked, threads, jpeg in configs:
            u = _bench.Usage()
            t0 = time.perf_counter()
            try:
                g = make(a.index, baked, a.batch, a.res, threads, jpeg)
                for _ in range(a.warmup):
                    next(g)
                tr = contextlib.nullcontext()
                if a.trace:
                    import forebay as fb

                    os.makedirs(a.trace, exist_ok=True)
                    tr = fb.trace(os.path.join(a.trace, f"{name}-{jpeg}-t{threads}-r{rep}.json"))
                with u, tr:
                    r = C.time_loader(g, a.steps, 0)
                g.close()
                rec = dict(rep=rep, data=name, threads=threads, jpeg=jpeg, res=a.res, batch=a.batch,
                           img_s=r["img_s"], cores=u.cores, machine_cores=u.machine_cores,
                           sm=u.mean("sm"), pcie_rx_gbs=u.mean("pcie_rx") / 1e3, s=time.perf_counter() - t0,
                           gpu=torch.cuda.get_device_name(0))
            except Exception as e:  # noqa: BLE001 (one failing config must not stop the sweep)
                rec = dict(rep=rep, data=name, threads=threads, jpeg=jpeg, error=repr(e)[:300])
            print(f"  rep {rep} {name:6s} jpeg={jpeg} threads={threads:2d}: "
                  + (f"{rec['img_s']:7.0f} img/s  cores {rec['cores']:.1f} (machine {rec['machine_cores']:.1f})  "
                     f"SM {rec['sm']:.0f}%" if "img_s" in rec else rec["error"]), flush=True)
            print("LOADERSWEEP " + json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
