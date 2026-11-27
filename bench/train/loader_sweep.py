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


def make(index, baked, batch, res, threads, jpeg, num_classes=1000, block_reads=False, info=None, tuning=None,
         share=0.25):
    import forebay as fb
    import torch

    p = fb.Pipeline(fb.Plan(fb.Dataset(index), batch=batch, seed=0)).image(size=res, scale=(0.08, 1.0), jpeg=jpeg,
                                                                                       jpeg_share=share)
    if baked:
        from forebay.bake import baked_pipeline

        p = baked_pipeline(p, baked, block_reads=block_reads)   # False: item reads; True: the block plan; "auto"
        if info is not None and p._bake_plan is not None:
            from forebay.bake import describe_bake_plan

            info["plan"] = describe_bake_plan(p._bake_plan)
    mean = torch.tensor(C.MEAN, device="cuda").view(1, 3, 1, 1).half() * 255
    std = torch.tensor(C.STD, device="cuda").view(1, 3, 1, 1).half() * 255
    tp = p.to_torch("cuda:0", threads=threads, tuning=tuning)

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
    ap.add_argument("--skip-asis", action="store_true", help="no as-is (source JPEG) configs")
    ap.add_argument("--block-reads", default="False", help="baked read modes, comma list of False / True / auto")
    ap.add_argument("--hw-threads", default="", help="as-is and baked with jpeg='hardware' at these threads")
    ap.add_argument("--hw-shares", default="0.25", help="jpeg_share values for the hardware configs")
    ap.add_argument("--chunks", default="", help="as-is CPU decode with Tuning(decode_chunk=K) for these K ...")
    ap.add_argument("--chunk-threads", default="24,32", help="... at these threads")
    ap.add_argument("--trace", help="directory: record a forebay trace (Chrome JSON) of each config's timed batches")
    a = ap.parse_args()
    import torch

    configs = [] if a.skip_asis else [("as-is", None, t, "cpu") for t in map(int, a.threads.split(","))]
    modes = {"False": False, "True": True, "auto": "auto"}
    if a.baked:
        configs += [(f"baked-{m}" if a.block_reads != "False" else "baked", a.baked, t, "cpu", modes[m])
                    for m in a.block_reads.split(",") for t in map(int, a.threads.split(","))]
    configs += [("as-is", None, t, "gpu") for t in map(int, a.gpu_jpeg_threads.split(",")) if t]
    configs = [c if len(c) == 5 else (*c, False) for c in configs]
    configs = [(*c, None) for c in configs]
    for sh in (float(x) for x in a.hw_shares.split(",") if x):
        for t in (int(x) for x in a.hw_threads.split(",") if x):
            configs.append((f"as-is-share{sh}", None, t, "hardware", False, None))
            if a.baked:
                configs.append((f"baked-share{sh}", a.baked, t, "hardware", "auto", None))
    import forebay as fb

    for k in (int(x) for x in a.chunks.split(",") if x):
        for t in (int(x) for x in a.chunk_threads.split(",") if x):
            configs.append((f"as-is-chunk{k}", None, t, "cpu", False, fb.Tuning(decode_chunk=k)))
    for rep in range(a.reps):
        for name, baked, threads, jpeg, block_reads, tuning in configs:
            u = _bench.Usage()
            t0 = time.perf_counter()
            try:
                info = {}
                share = float(name.split("share")[1]) if "share" in name else 0.25
                g = make(a.index, baked, a.batch, a.res, threads, jpeg, block_reads=block_reads, info=info,
                         tuning=tuning, share=share)
                for _ in range(a.warmup):
                    next(g)
                tr = contextlib.nullcontext()
                if a.trace:
                    import forebay as fb

                    os.makedirs(a.trace, exist_ok=True)
                    tr = fb.trace(os.path.join(a.trace, f"{name}-{jpeg}-t{threads}-r{rep}.json"))
                with u, tr:
                    r = C.time_loader(g, a.steps, 0)
                if jpeg == "hardware":
                    try:
                        line = next(x for x in g.gi_frame.f_locals["tp"].explain(print_report=False)["summary"]
                                    if x.startswith("batched JPEG decode:"))
                        info["hw"] = line
                    except Exception as e:  # noqa: BLE001
                        info["hw"] = repr(e)[:200]
                g.close()
                rec = dict(rep=rep, data=name, threads=threads, jpeg=jpeg, res=a.res, batch=a.batch,
                           img_s=r["img_s"], cores=u.cores, machine_cores=u.machine_cores,
                           sm=u.mean("sm"), pcie_rx_gbs=u.mean("pcie_rx") / 1e3, s=time.perf_counter() - t0,
                           gpu=torch.cuda.get_device_name(0), block_reads=str(block_reads), **info)
            except Exception as e:  # noqa: BLE001 (one failing config must not stop the sweep)
                rec = dict(rep=rep, data=name, threads=threads, jpeg=jpeg, error=repr(e)[:300])
            print(f"  rep {rep} {name:6s} jpeg={jpeg} threads={threads:2d}: "
                  + (f"{rec['img_s']:7.0f} img/s  cores {rec['cores']:.1f} (machine {rec['machine_cores']:.1f})  "
                     f"SM {rec['sm']:.0f}%" if "img_s" in rec else rec["error"]), flush=True)
            print("LOADERSWEEP " + json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
