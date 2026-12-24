"""Run zoo benches here: each entry's `bench.py` in its own process, with a time box, one after another.

    python zoo/run.py                                   # every entry, data under ~/.cache/claude-scratch
    python zoo/run.py image_cls_timm clip_wds --out runs/today
    python zoo/run.py --root /data/zoo --primes /scratch/primes   # prime afresh (and time it) into /scratch/primes

Each entry's log goes to OUT/<entry>.log and its result lines (ZOOBENCH, ZOOPROFILE) to OUT/results.jsonl, with
the load average before the entry started: a bench on a busy machine measures the machine. Run one bench job at a
time.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import entries  # noqa: E402


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="entries to run (default: all, in entries.ENTRIES order)")
    ap.add_argument("--root", default=entries.DEFAULT_ROOT, help="the data root the datasets were indexed under")
    ap.add_argument("--primes", help="prime into DIR/<entry> instead of the prepared primed datasets")
    ap.add_argument("--out", default=os.path.join("zoo-runs", time.strftime("%Y%m%d-%H%M%S")))
    ap.add_argument("--timeout", type=int, default=5400, help="seconds per entry")
    ap.add_argument("--env", action="append", default=[], metavar="K=V", help="extra environment for the benches")
    ap.add_argument("--quick", action="store_true", help="shorter runs, and no tuned row beside a primed one")
    a = ap.parse_args(argv)
    names = a.names or list(entries.ENTRIES)
    unknown = [n for n in names if n not in entries.ENTRIES]
    if unknown:
        ap.error(f"unknown entries {unknown}; known: {', '.join(entries.ENTRIES)}")
    os.makedirs(a.out, exist_ok=True)
    env = dict(os.environ, **dict(kv.split("=", 1) for kv in a.env), **({"ZOO_QUICK": "1"} if a.quick else {}))
    failed = []
    for name in names:
        args = entries.args(name, a.root)
        if a.primes and name in entries.PRIMED:
            args[entries.PRIMED[name]] = os.path.join(a.primes, name)
        load = os.getloadavg()[0]
        log = os.path.join(a.out, f"{name}.log")
        print(f"=== {name} {time.strftime('%H:%M:%S')} load {load:.1f}", flush=True)
        t0 = time.time()
        with open(log, "w") as f:
            try:
                rc = subprocess.run([sys.executable, "-u", os.path.join(HERE, name, "bench.py"), *args], stdout=f,
                                    stderr=subprocess.STDOUT, env=env, timeout=a.timeout).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        dt = time.time() - t0
        rows = []
        with open(log, errors="replace") as f:
            for line in f:
                for tag in ("ZOOBENCH", "ZOOPROFILE"):
                    if line.startswith(tag + " "):
                        rows.append({"kind": tag.lower(), **json.loads(line[len(tag) + 1:])})
        with open(os.path.join(a.out, "results.jsonl"), "a") as f:
            f.write(json.dumps({"entry": name, "rc": rc, "s": round(dt, 1), "load_before": round(load, 2),
                                "rows": rows}) + "\n")
        bench = [r for r in rows if r["kind"] == "zoobench"]
        for r in bench:
            for k, v in r["samples_per_s"].items():
                print(f"  {k:40s} {v:10.0f}/s")
        print(f"--- {name} rc={rc} {dt:.0f} s", flush=True)
        if rc != 0 or not bench:
            failed.append(name)
    print(f"done; {len(names) - len(failed)} of {len(names)} entries reported" + (f"; failed: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
