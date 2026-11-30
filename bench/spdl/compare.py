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
    "image": (["spdl", "forebay", "forebay-baked", "forebay-baked-output"], "images/s", 1200, 20),
    "video": (["spdl-cpu8", "spdl-nvdec", "forebay-nvdec", "forebay-hybrid", "forebay-baked"], "frames/s", 200, 10),
    "vcls": (["spdl", "forebay", "forebay-hybrid", "forebay-baked"], "clips/s", 160, 10),
}
BAKED = os.path.expanduser("~/.cache/claude-scratch/baked")  # forebay-baked: fb.prime_for + fb.tune, cached
MANIFEST_BIN = os.path.expanduser("~/git/forebay/target/release/forebay-manifest")


def source_pipe(case, data, decode=None):
    """The case's forebay pipeline on the original data (what a user starts from). decode: a VideoDecode
    name (CLI)."""
    import forebay as fb

    decode = fb.VideoDecode(decode or "hybrid")

    if case == "image":
        return (fb.Pipeline(fb.Plan(fb.Dataset(f"{data}/in500/val/lance-sorted"), batch=32, shuffle=fb.Shuffle.NONE))
                .image(224, crop=fb.Crop.NONE, letterbox=True, resize=fb.Resize.GPU).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=16))))
    if case == "video":
        import numpy as np

        ds = fb.Dataset(f"{data}/k400/lance/val320g05")
        mf = int(np.nanmax(fb.attributes(ds)["frames"])) + 2
        return (fb.Pipeline(fb.Plan(ds, batch=1, shuffle=fb.Shuffle.NONE))
                .video(frames=mf, whole=True, size=(222, 222), decode=decode).to_torch("cuda:0"))
    sys.path.insert(0, HERE)
    from video_classification_forebay import forebay_pipeline

    ns = argparse.Namespace(dataset=f"{data}/k400/lance/val320g05", num_frames=16, frame_width=112,
                            frame_height=112, batch_size=16, subclip_duration=0.5)
    return forebay_pipeline(ns, 0, 1, decode=decode, raw=True)


def prepare(case, data, store=None):
    """What a downstream user does: prime_for the pipeline, tune the primed pipeline, save both. store: a
    PrimeStore name (CLI)."""
    import forebay as fb

    store = fb.PrimeStore(store or "compact")
    out = os.path.join(BAKED, case + ("-output" if store is fb.PrimeStore.OUTPUT else ""))
    if os.path.exists(os.path.join(out, "tuning.json")):
        return
    pipe = source_pipe(case, data)
    if os.path.exists(os.path.join(out, "_forebay", "rows.arrow")):  # primed before: tune only
        from forebay.priming import primed_pipeline

        tr = fb.tune(primed_pipeline(pipe, out), batches=60 if case != "image" else 150, repeats=2, min_gain=0.05)
        print(tr.text(), flush=True)
        tr.tuning.save(os.path.join(out, "tuning.json"), note="fb.tune on the prime_for pipeline")
        return
    os.environ["PATH"] = os.path.dirname(MANIFEST_BIN) + os.pathsep + os.environ["PATH"]  # choose_gop
    rows = range(200) if case == "video" else None
    t = time.monotonic()
    rep = fb.prime_for(pipe, out, rows=rows, manifest_bin=MANIFEST_BIN, tmpdir=BAKED, verify=8, store=store)
    bake_s = time.monotonic() - t
    print(rep.text(), flush=True)
    tr = fb.tune(rep.pipeline, batches=60 if case != "image" else 150, repeats=2, min_gain=0.05)
    print(tr.text(), flush=True)
    tr.tuning.save(os.path.join(out, "tuning.json"), note=f"fb.tune on the prime_for pipeline; prime {bake_s:.0f} s")
    with open(os.path.join(out, "prime.txt"), "w") as f:
        f.write(rep.text() + "\n" + tr.text() + f"\nbake time {bake_s:.0f} s\n")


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
        pipe = source_pipe(case, data)
        if which.startswith("forebay-baked"):
            pipe = primed(case, data, "output" if which.endswith("-output") else "compact")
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
        pipe = primed(case, data) if which == "forebay-baked" else source_pipe(case, data, which.split("-")[1])
        return iter(pipe), lambda b: int((b[1]["frame"][0] >= 0).sum()), lambda: None
    if case == "vcls":
        sys.path.insert(0, SPDL)
        sys.path.insert(0, HERE)
        import video_loader_compare as V

        a = argparse.Namespace(data_dir=f"{data}/k400/spdl-tree", dataset=f"{data}/k400/lance/val320g05",
                               batch_size=16)
        if which == "forebay-hybrid":
            sys.path.insert(0, HERE)
            import forebay as fb
            from video_classification_forebay import forebay_pipeline

            ns = argparse.Namespace(dataset=a.dataset, num_frames=16, frame_width=112, frame_height=112,
                                    batch_size=16, subclip_duration=0.5)
            it = iter(forebay_pipeline(ns, 0, 1, decode=fb.VideoDecode.HYBRID))
        elif which == "forebay-baked":
            from video_classification_forebay import as_spdl_batches

            it = iter(as_spdl_batches(primed(case, data)))
        else:
            it = iter(V.spdl_loader(a) if which == "spdl" else V.forebay_loader(a))
        return it, lambda b: b["video"].shape[0], lambda: None
    raise SystemExit(f"unknown case {case}")


# Files each loader reads, read once right before its measurements (page cache warm; one
# loader's data at a time: the image case's four copies together exceed the page cache).
WARM = {("image", "spdl"): "in500/val/folder", ("image", "forebay"): "in500/val/lance-sorted",
        ("video", "spdl"): "k400/val320g05", ("video", "forebay"): "k400/lance/val320g05",
        ("vcls", "spdl"): "k400/val320g05", ("vcls", "forebay"): "k400/lance/val320g05"}


def _files(d):
    for root, _, files in os.walk(d, followlinks=True):
        for f in files:
            yield os.path.join(root, f)


def warm(case, which, data):
    """Make exactly this loader's data resident: drop the page cache of the other copies this
    harness reads (posix_fadvise DONTNEED; our own files), then read the loader's twice (one pass
    lands on the inactive list and evicts itself). Returns the share of its bytes resident."""
    if which.startswith("forebay-baked"):
        d = os.path.join(BAKED, case + ("-output" if which.endswith("-output") else ""))
    else:
        d = os.path.join(data, WARM[(case, "spdl" if which.startswith("spdl") else "forebay")])
    others = {os.path.join(data, x) for x in WARM.values()} | {
        os.path.join(BAKED, x) for x in (os.listdir(BAKED) if os.path.isdir(BAKED) else [])}
    others |= {os.path.join(data, x) for x in ("flow/sintel", "latents", "medical")}
    for o in others - {d}:
        for f in _files(o):
            try:
                fd = os.open(f, os.O_RDONLY)
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                os.close(fd)
            except OSError:
                pass
    for _ in range(2):
        for f in _files(d):
            with open(f, "rb") as fh:
                while fh.read(16 << 20):
                    pass
    return resident(d)


def resident(d) -> float:
    """Share of the bytes under `d` in the page cache (fincore), or -1 if unavailable."""
    tot = res = 0
    for f in _files(d):
        try:
            out = subprocess.run(["fincore", "-b", "-n", "-o", "RES,SIZE", f], capture_output=True, text=True).stdout.split()
            res, tot = res + int(out[0]), tot + int(out[1])
        except (OSError, ValueError, IndexError):
            return -1.0
    return res / max(tot, 1)


def primed(case, data, store=None):
    """The case's pipeline on its prime_for prime, with the saved fb.tune result."""
    import forebay as fb
    from forebay.priming import primed_pipeline

    store = fb.PrimeStore(store or "compact")
    out = os.path.join(BAKED, case + ("-output" if store is fb.PrimeStore.OUTPUT else ""))
    return primed_pipeline(source_pipe(case, data), out).tuned(fb.Tuning.load(os.path.join(out, "tuning.json")))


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
    if len(sys.argv) > 1 and sys.argv[1] == "prepare":
        return prepare(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else DATA,
                       sys.argv[4] if len(sys.argv) > 4 else "compact")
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
    dirty = bool(suite.git("status", "--porcelain", "--untracked-files=no", "--", ".", ":!bench/roofline/results"))
    failed = []
    from resources import machine_quiet

    quiet = machine_quiet()
    if not quiet["quiet"]:
        print(f"machine busy (GPU {quiet['gpu_util']:.0f}%, {quiet['cpu_busy']:.1f} cores busy, other GPU processes "
              f"{quiet['others']}): records marked noisy, no regression verdicts", flush=True)
    for case, (loaders, unit, _, _) in CASES.items():
        if a.only and case not in a.only.split(","):
            continue
        res = {}
        for w in loaders:
            if w.startswith("forebay-baked"):
                subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "prepare", case, a.data,
                                "output" if w.endswith("-output") else "compact"], check=True)
        for w in loaders:
            res_share = warm(case, w, a.data)
            if 0 <= res_share < 0.98:
                print(f"{case} {w}: only {100 * res_share:.0f}% of its data is resident after warming", flush=True)
            runs = [dict(measure(case, w, a.data), resident=res_share) for _ in range(a.repeats)]
            # A run during which another process held GPU memory (a job started mid-run) is noisy.
            run_noisy = any((r.get("vram_other_gb") or 0) > 0.5 for r in runs)
            if run_noisy:
                print(f"{case} {w}: another process used the GPU during these runs: noisy", flush=True)
            rate = statistics.median(r["rate"] for r in runs)
            ttfb = statistics.median(r["ttfb_s"] for r in runs)
            res[w] = (rate, ttfb)
            name = f"spdl/{case}/{w}"
            prev = [p["median"] for p in past if p["workload"] == name and p.get("metric") == "rate"]
            note = ""
            prev = [p["median"] for p in past if p["workload"] == name and p.get("metric") == "rate"
                    and not p.get("noisy")]
            if quiet["quiet"] and not run_noisy and w.startswith("forebay") and prev and rate < max(prev) * (1 - a.tol):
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
                       "noisy": not quiet["quiet"] or run_noisy, "background": quiet, "runs": runs, **r}
                past.append(rec)
                if not a.no_save:
                    with open(path, "a") as f:
                        f.write(json.dumps(rec) + "\n")
        fb_raw = max(v[0] for k, v in res.items() if k.startswith("forebay") and not k.startswith("forebay-baked"))
        fb_best = max(v[0] for k, v in res.items() if k.startswith("forebay"))
        sp_best = max(v[0] for k, v in res.items() if k.startswith("spdl"))
        fb_t = min(v[1] for k, v in res.items() if k.startswith("forebay"))
        sp_t = min(v[1] for k, v in res.items() if k.startswith("spdl"))
        ahead = fb_best > sp_best
        if not ahead and quiet["quiet"]:
            failed.append(f"spdl/{case} (forebay behind)")
        print(f"{case:6s} best forebay / best SPDL: same data {fb_raw / sp_best:.2f}x"
              + (f", forebay-baked (prime_for + tune) {res['forebay-baked'][0] / sp_best:.2f}x" if "forebay-baked" in res else "")
              + (f", output prime {res['forebay-baked-output'][0] / sp_best:.2f}x" if "forebay-baked-output" in res else "")
              + f"; first batch {fb_t:.2f} s vs {sp_t:.2f} s" + ("" if ahead else "  FOREBAY BEHIND"), flush=True)
    print(f"machine {mach}, commit {commit}{' (dirty)' if dirty else ''}; "
          + (f"FAILED: {', '.join(failed)}" if failed else "forebay ahead everywhere, no regressions"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
