"""Peak memory of planning a prime, and of a cold shard worker, as the row count grows.

Builds a synthetic dataset of N tiny blobs (cached under DIR/rows-N), then, each in a fresh process:

- plan: `forebay.prime(ds, out, order=pipe, dry_run=True)` with a globally shuffled pipeline (the order, the blob
  table, the shard cut; nothing written);
- shard: `priming.shard(...)`, cut into 1 MB shards (about 65,000 rows each);
- worker: `priming.run(shard)` of one of those shards, in a cold process.

Each line reports the process's peak RSS above its RSS after `import forebay`, and the wall time.

    python bench/prime_memory.py DIR 100000 1000000 10000000 [--kinds=plan,shard,worker]
"""
import dataclasses
import json
import os
import resource
import subprocess
import sys
import time

import numpy as np


def _rss_mb() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return float("nan")


def build(root: str, n: int) -> str:
    """A dataset of n rows: a 16-byte blob each, a label, written in batches of 100k."""
    from forebay import writer

    ds = os.path.join(root, f"rows-{n}")
    if os.path.exists(os.path.join(ds, "_forebay")):
        return ds
    rng = np.random.default_rng(0)
    schema = {"blob": writer.Blob(), "label": np.int64}
    with writer.Writer(ds, schema) as w:
        for a in range(0, n, 100_000):
            k = min(100_000, n - a)
            w.write({"blob": [rng.bytes(16) for _ in range(k)], "label": rng.integers(0, 100, k)})
    return ds


def measure(kind: str, ds: str, out: str) -> dict:
    """Run one measurement in this process (called in a fresh subprocess)."""
    import forebay
    from forebay import priming

    base = _rss_mb()
    t = time.perf_counter()
    pipe = forebay.Pipeline(forebay.Plan(forebay.Dataset(ds), global_batch_size=256, seed=0)).tensor("blob", forebay.DType.UINT8,
                                                                                          (16,))
    if kind == "plan":
        forebay.prime(forebay.Dataset(ds), out, order=pipe, dry_run=True)
    elif kind == "shard":  # (1 MB shards: about 65,000 of these 16-byte rows each, many shards per run)
        shards = priming.shard(forebay.Dataset(ds), out, order=pipe, file_mb=1)
        with open(out + ".task.json", "w") as f:  # (what a coordinator hands a worker: one Shard)
            json.dump(dataclasses.asdict(shards[len(shards) // 2]), f)
    else:  # worker: the Shard it was handed, in a cold process
        with open(out + ".task.json") as f:
            priming.run(priming.Shard(**json.load(f)))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return {"kind": kind, "peak_mb_above_import": round(peak - base, 1), "s": round(time.perf_counter() - t, 2)}


def main() -> None:
    if sys.argv[1] == "--measure":
        print(json.dumps(measure(sys.argv[2], sys.argv[3], sys.argv[4])))
        return
    root = sys.argv[1]
    flags = [a for a in sys.argv[2:] if a.startswith("--kinds=")]
    kinds = flags[0].split("=", 1)[1].split(",") if flags else ["plan", "shard", "worker"]
    run = time.strftime("%Y%m%d-%H%M%S")  # (a fresh output per run: shards already done are not run again)
    for n in (int(x) for x in sys.argv[2:] if not x.startswith("--")):
        ds = build(root, n)
        out = os.path.join(root, f"prime-{n}-{run}")
        for kind in kinds:
            r = subprocess.run([sys.executable, __file__, "--measure", kind, ds, out], capture_output=True, text=True)
            line = r.stdout.strip().splitlines()[-1] if r.returncode == 0 else f"failed: {r.stderr[-400:]}"
            print(f"{n:>11,} rows  {line}", flush=True)


if __name__ == "__main__":
    main()
