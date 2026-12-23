"""The roofline suite: every lane workload against this machine's ceilings, recorded for regression
tracking.

    python bench/roofline/suite.py --data DATASETS [--only tensor,flow] [--repeats 3] [--tol 0.05] [--no-save]

Runs bench/roofline/lanes.py per workload (median of --repeats runs, each in its own process, data
warm), appends one record per workload to bench/roofline/results/<machine>.jsonl (machine = CPU
and GPU model; date, commit, dirty flag, median and runs) and compares each median with the best
earlier record of the same workload on this machine: a drop of more than --tol fails (exit 1).
Run it after any change that can move throughput; commit the results file with the change.
DATASETS holds latents/lance-small, flow/sintel/training, medical/spleen-raw.
"""
import argparse
import datetime
import json
import os
import re
import statistics
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))

# name -> (lanes.py args with {d} = DATASETS, metric compared)
WORKLOADS = {
    "roof": (["roof", "{d}/latents/lance-small"], None),
    "tensor": (["tensor", "{d}/latents/lance-small", "--batches", "400"], "gbps"),
    "flow": (["flow", "{d}/flow/sintel/training", "--batches", "600"], "gbps"),
    "python": (["python", "{d}/latents/lance-small", "--batches", "200"], "gbps"),
    "patches": (["patches", "{d}/medical/spleen-raw", "--batch", "2", "--batches", "1500"], "samples_s"),
    # 16 KiB frames (forebay.ingest.volumes' default since 3493e65+): decompress=fb.Decompress.AUTO -> nvCOMP on the GPU.
    "patches-gpu": (["patches", "{d}/medical/spleen-f16", "--batch", "2", "--batches", "1500"], "samples_s"),
    "sintel": (["sintel", "{d}/flow/sintel/training", "--batch", "4", "--batches", "400"], "samples_s"),
    "sintel-fbzc": (["sintel-fbzc", "{d}/flow/sintel/training", "--batch", "4", "--batches", "400",
                     "--decompress", "gpu"], "samples_s"),
}


# Wider tolerances where run-to-run spread is wide (dev box, 2026-11-25: sintel-fbzc 958-1154,
# patches 645-706 pairs / patches per s within one suite run).
TOL = {"sintel-fbzc": 0.15, "patches": 0.08, "patches-gpu": 0.1, "sintel": 0.08}


def machine() -> str:
    """CPU and GPU model, normalised (no host names or user details)."""
    cpu = "cpu"
    try:
        with open("/proc/cpuinfo") as f:
            m = re.search(r"model name\s*:\s*(.+)", f.read())
            cpu = m.group(1) if m else cpu
    except OSError:
        pass
    cpu = re.sub(r"(AMD|Intel\(R\)|Core\(TM\)|\(R\)|\(TM\)|CPU|Processor|[0-9]+-Core|@.*)", " ", cpu)
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True).stdout.splitlines()[0]
    except (OSError, IndexError):
        gpu = "nogpu"
    gpu = re.sub(r"(NVIDIA|GeForce)", " ", gpu)
    norm = lambda s: re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")  # noqa: E731
    return f"{norm(cpu)}_{norm(gpu)}"


def git(*args) -> str:
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True).stdout.strip()


def run_once(args, py) -> dict:
    p = subprocess.run([py, "-u", os.path.join(HERE, "lanes.py"), *args, "--json"], capture_output=True, text=True,
                       timeout=1800)
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    raise RuntimeError(f"lanes.py {' '.join(args)} failed:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.expanduser("~/.cache/claude-scratch/datasets"))
    ap.add_argument("--only", default="")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    names = [n for n in WORKLOADS if not a.only or n in a.only.split(",")]
    mach = machine()
    path = os.path.join(HERE, "results", f"{mach}.jsonl")
    past = []
    if os.path.exists(path):
        with open(path) as f:
            past = [json.loads(x) for x in f if x.strip()]
    commit, dirty = git("rev-parse", "--short", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no", "--", ".", ":!bench/roofline/results"))
    failed = []
    from resources import machine_quiet

    quiet = machine_quiet()
    if not quiet["quiet"]:
        print(f"machine busy (GPU {quiet['gpu_util']:.0f}%, {quiet['cpu_busy']:.1f} cores busy): records marked noisy, "
              "no regression verdicts", flush=True)
    for n in names:
        args, metric = WORKLOADS[n]
        args = [x.format(d=a.data) for x in args]
        runs = [run_once(args, sys.executable) for _ in range(1 if metric is None else a.repeats)]
        rec = {"date": datetime.date.today().isoformat(), "commit": commit, "dirty": dirty, "machine": mach,
               "workload": n, "metric": metric, "note": a.note, "noisy": not quiet["quiet"], "background": quiet,
               "runs": runs}
        if metric is None:
            rec["median"] = runs[0]
            print(f"{n}: " + ", ".join(f"{k} {v:.2f}" for k, v in runs[0].items()))
        else:
            med = statistics.median(r[metric] for r in runs)
            rec["median"] = med
            prev = [p["median"] for p in past if p["workload"] == n and p.get("metric") == metric
                    and not p.get("noisy")]
            best = max(prev) if prev else None
            verdict = "first record" if best is None else f"{100 * (med / best - 1):+.1f}% vs best {best:.2f}"
            bad = quiet["quiet"] and best is not None and med < best * (1 - TOL.get(n, a.tol))
            if bad:
                failed.append(n)
            print(f"{n}: {metric} {med:.2f} (runs {', '.join(f'{r[metric]:.2f}' for r in runs)}); {verdict}"
                  + ("  REGRESSION" if bad else ""))
        past.append(rec)
        if not a.no_save:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a") as f:
                f.write(json.dumps(rec) + "\n")
    print(f"machine {mach}, commit {commit}{' (dirty)' if dirty else ''}"
          + (f"; regressions: {', '.join(failed)}" if failed else "; no regressions"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
