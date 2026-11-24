"""forebay vs SPDL (v0.8.1 examples) on the loader-level comparisons, timed identically, recorded for
regression tracking.

    python bench/spdl/compare.py [--data DATASETS] [--only image,video,vcls] [--repeats 2] [--no-save]
    python bench/spdl/compare.py run CASE LOADER      (one measurement; prints RESULT {...})

Cases (SPDL's pipelines are built from its own example code, iterated here):
- image: ImageNet val in storage order, decode + fit inside 224 x 224 (letterbox), batch 32 on the GPU
  (examples/image_dataloading.py; forebay: bench/spdl/image_dataloading_forebay.py's pipeline).
- video: whole videos (every frame), 222 x 222, 200 K400 videos (examples/video_dataloading.py, CPU
  8 threads or --nvdec; forebay NVDEC or hybrid).
- vcls: video_classification's loader: first 0.5 s, 16 linspace frames, 112 x 112, batch 16
  (bench/spdl/video_loader_compare.py's loaders).

Metrics, the same for both loaders: time to first batch (from just before the loader is built,
torch imported but CUDA not yet initialised - SPDL forks workers, which must happen before CUDA
init - to the first batch on the GPU: what a training script waits for) and throughput after a warm-up (frames/s,
images/s or clips/s; frames counted correctly for SPDL's video example, whose own benchmark counts
image rows). Each measurement runs in its own process session (killed after: SPDL's subprocess
backend). Records go to bench/roofline/results/<machine>.jsonl as spdl/<case>/<loader>; the run
fails if forebay's best loader no longer beats SPDL's best in a case, or regresses vs its best record.
"""
import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SPDL = os.path.expanduser("~/.cache/claude-scratch/ext/spdl-0.8.1")
DATA = os.path.expanduser("~/.cache/claude-scratch/datasets")

# case -> loaders, unit, items measured, warm-up items
CASES = {
    "image": (["spdl", "forebay"], "images/s", 1200, 20),
    "video": (["spdl-cpu8", "spdl-nvdec", "forebay-nvdec", "forebay-hybrid"], "frames/s", 200, 10),
    "vcls": (["spdl", "forebay", "forebay-hybrid"], "clips/s", 160, 10),
}


def _spdl_example(name):
    sys.path.insert(0, os.path.join(SPDL, "examples"))
    import importlib

    return importlib.import_module(name)


def loader(case, which, data):
    """(iterator, count(item) -> units, close) for one case / loader."""
    import forebay as fb

    if case == "image":
        if which == "spdl":
            m = _spdl_example("image_dataloading")
            args = m._parse_args(["--input-flist", f"{data}/in500/val/flist-sorted.txt", "--prefix", "",
                                  "--worker-id=0", "--num-workers=1"])
            p = m._get_pipeline(args)
            ctx = p.auto_stop()
            ctx.__enter__()
            return iter(p.get_iterator()), lambda x: x.shape[0], lambda: ctx.__exit__(None, None, None)
        pipe = (fb.Pipeline(fb.Plan(fb.Dataset(f"{data}/in500/val/lance-sorted"), batch=32, shuffle="none"))
                .image(224, crop="none", letterbox=True, resize="gpu").to_torch("cuda:0", threads=16))
        return iter(pipe), lambda b: b[1]["image"].shape[0], lambda: None
    if case == "video":
        if which.startswith("spdl"):
            m = _spdl_example("video_dataloading")
            a = ["--input-flist", f"{data}/k400/flist-200.txt", "--num-threads", "8", "--worker-id=0",
                 "--num-workers=1"] + (["--nvdec"] if which == "spdl-nvdec" else [])
            p = m._get_pipeline(m._parse_args(a))
            ctx = p.auto_stop()
            ctx.__enter__()
            return iter(p.get_iterator()), lambda x: x.shape[0], lambda: ctx.__exit__(None, None, None)
        ds = fb.Dataset(f"{data}/k400/lance/val320g05")
        import numpy as np

        mf = int(np.nanmax(fb.attributes(ds)["frames"])) + 2
        pipe = (fb.Pipeline(fb.Plan(ds, batch=1, shuffle="none"))
                .video(frames=mf, whole=True, size=(222, 222), decode=which.split("-")[1]).to_torch("cuda:0"))
        return iter(pipe), lambda b: int((b[1]["frame"][0] >= 0).sum()), lambda: None
    if case == "vcls":
        sys.path.insert(0, SPDL)
        sys.path.insert(0, HERE)
        import video_loader_compare as V

        a = argparse.Namespace(data_dir=f"{data}/k400/spdl-tree", dataset=f"{data}/k400/lance/val320g05",
                               batch_size=16)
        if which == "forebay-hybrid":
            sys.path.insert(0, HERE)
            from video_classification_forebay import forebay_pipeline

            ns = argparse.Namespace(dataset=a.dataset, num_frames=16, frame_width=112, frame_height=112,
                                    batch_size=16, subclip_duration=0.5)
            it = iter(forebay_pipeline(ns, 0, 1, decode="hybrid"))
        else:
            it = iter(V.spdl_loader(a) if which == "spdl" else V.forebay_loader(a))
        return it, lambda b: b["video"].shape[0], lambda: None
    raise SystemExit(f"unknown case {case}")


# Files each case reads (both loaders' copies), read once before a measurement: page cache warm.
WARM = {"image": ["in500/val/lance-sorted", "in500/val/folder"], "video": ["k400/lance/val320g05", "k400/val320g05"],
        "vcls": ["k400/lance/val320g05", "k400/val320g05"]}


def warm(case, data):
    for d in WARM[case]:
        for root, _, files in os.walk(os.path.join(data, d), followlinks=True):
            for f in files:
                with open(os.path.join(root, f), "rb") as fh:
                    while fh.read(16 << 20):
                        pass


def run(case, which, data):
    import torch

    _, unit, n, warm = CASES[case]
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "roofline"))
    from resources import Sampler

    smp = Sampler().start()
    t0 = time.monotonic()
    it, count, close = loader(case, which, data)
    first = next(it)
    torch.cuda.synchronize()
    ttfb = time.monotonic() - t0
    got, k, t1 = 0, 1, None
    for x in it:
        k += 1
        if k == warm:
            torch.cuda.synchronize()
            t1, got = time.monotonic(), 0
        elif k > warm:
            got += count(x)
        if k >= n:
            break
    torch.cuda.synchronize()
    rate = got / (time.monotonic() - t1)
    usage = smp.stop(since=t1)
    del first
    print("RESULT " + json.dumps({"rate": rate, "ttfb_s": ttfb, "unit": unit, "items": k, **usage}), flush=True)
    try:
        close()
    finally:
        os._exit(0)


def measure(case, which, data):
    """One measurement in its own session. SPDL's forkserver children inherit stdout and outlive the
    run, so read until the RESULT line (never until EOF), then kill the whole session."""
    import threading

    p = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "run", case, which, "--data", data],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)

    def kill():
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    watchdog = threading.Timer(900, kill)
    watchdog.start()
    tail, res = [], None
    try:
        for line in p.stdout:
            if line.startswith("RESULT "):
                res = json.loads(line[7:])
                break
            tail = (tail + [line])[-40:]
    finally:
        watchdog.cancel()
        kill()
        p.wait()
    if res is None:
        raise RuntimeError(f"{case}/{which} failed:\n{''.join(tail)}")
    return res


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("case")
        ap.add_argument("which")
        ap.add_argument("--data", default=DATA)
        a = ap.parse_args()
        return run(a.case, a.which, a.data)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--only", default="")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--tol", type=float, default=0.08)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "roofline"))
    import suite

    mach = suite.machine()
    path = os.path.join(os.path.dirname(HERE), "roofline", "results", f"{mach}.jsonl")
    past = [json.loads(x) for x in open(path)] if os.path.exists(path) else []
    commit = suite.git("rev-parse", "--short", "HEAD")
    dirty = bool(suite.git("status", "--porcelain", "--untracked-files=no"))
    failed = []
    for case, (loaders, unit, _, _) in CASES.items():
        if a.only and case not in a.only.split(","):
            continue
        res = {}
        warm(case, a.data)
        for w in loaders:
            runs = [measure(case, w, a.data) for _ in range(a.repeats)]
            rate = statistics.median(r["rate"] for r in runs)
            ttfb = statistics.median(r["ttfb_s"] for r in runs)
            res[w] = (rate, ttfb)
            name = f"spdl/{case}/{w}"
            prev = [p["median"] for p in past if p["workload"] == name and p.get("metric") == "rate"]
            note = ""
            if w.startswith("forebay") and prev and rate < max(prev) * (1 - a.tol):
                failed.append(name)
                note = f"  REGRESSION vs best {max(prev):.0f}"
            md = lambda k: statistics.median(r.get(k, 0) for r in runs)  # noqa: E731
            print(f"{case:6s} {w:15s} {rate:9.1f} {unit}  first {ttfb:5.2f} s  CPU {md('cpu_cores'):4.1f} cores  "
                  f"RAM {md('rss_peak_gb'):5.2f} GB  VRAM {md('vram_peak_gb'):4.2f} GB  GPU {md('gpu_util'):3.0f}%  "
                  f"NVDEC {md('dec_util'):3.0f}%  PCIe {md('pcie_rx_gbps'):5.2f} GB/s  disk {md('disk_read_gbps'):4.2f} GB/s"
                  f"  load {md('load_avg_start'):4.1f}"
                  f"  (runs {', '.join(f'{r['rate']:.0f}' for r in runs)}){note}", flush=True)
            recs = [{"metric": "rate", "median": rate}, {"metric": "ttfb_s", "median": ttfb, "lower_is_better": True}]
            for r in recs:
                rec = {"date": time.strftime("%Y-%m-%d"), "commit": commit, "dirty": dirty, "machine": mach,
                       "workload": name, "unit": unit if r["metric"] == "rate" else "s", "note": a.note,
                       "runs": runs, **r}
                past.append(rec)
                if not a.no_save:
                    with open(path, "a") as f:
                        f.write(json.dumps(rec) + "\n")
        fb_best = max(v[0] for k, v in res.items() if k.startswith("forebay"))
        sp_best = max(v[0] for k, v in res.items() if k.startswith("spdl"))
        fb_t = min(v[1] for k, v in res.items() if k.startswith("forebay"))
        sp_t = min(v[1] for k, v in res.items() if k.startswith("spdl"))
        ahead = fb_best > sp_best
        if not ahead:
            failed.append(f"spdl/{case} (forebay behind)")
        print(f"{case:6s} best forebay / best SPDL: {fb_best / sp_best:.2f}x throughput, first batch "
              f"{fb_t:.2f} s vs {sp_t:.2f} s" + ("" if ahead else "  FOREBAY BEHIND"), flush=True)
    print(f"machine {mach}, commit {commit}{' (dirty)' if dirty else ''}; "
          + (f"FAILED: {', '.join(failed)}" if failed else "forebay ahead everywhere, no regressions"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
