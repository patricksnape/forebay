"""Page-cache hygiene for L0 (warm) runs: evict everything else, warm the target, check residency.

    python -m loadbench.cache warm TARGET... [--evict ROOT...] [--min 0.98]

Read-once pages lose to pages read twice (the kernel's active list), so a dataset that was just
`cat`-warmed can be evicted under a bigger, recently re-read one. Exits 1 if the targets are less
than --min resident after warming.
"""
import argparse
import os
import sys

from loadbench.run import evict


def files(root):
    if os.path.isfile(root):
        return [root]
    return [os.path.join(d, f) for d, _, fs in os.walk(root, followlinks=True) for f in fs]


def resident(paths):
    """(resident bytes, total bytes), via util-linux fincore."""
    import subprocess

    res = tot = 0
    for i in range(0, len(paths), 500):
        out = subprocess.run(["fincore", "--bytes", "--noheadings", "--output", "RES,SIZE", *paths[i:i + 500]],
                             capture_output=True, text=True).stdout
        for line in out.split("\n"):
            if line.strip():
                r, t = line.split()[:2]
                res, tot = res + int(r), tot + int(t)
    return min(res, tot), tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["warm", "check"])
    ap.add_argument("targets", nargs="+")
    ap.add_argument("--evict", nargs="*", default=[])
    ap.add_argument("--min", type=float, default=0.98)
    a = ap.parse_args()
    tgt = [f for t in a.targets for f in files(os.path.realpath(t))]
    keep = set(tgt)
    for r in a.evict:
        for f in files(r):
            if os.path.realpath(f) not in keep:
                try:
                    evict(f)
                except OSError:
                    pass
    if a.cmd == "warm":
        # Twice: a second access moves the pages to the active list, where read-once data (other
        # datasets, other jobs' files) no longer pushes them out.
        for _ in range(2):
            for f in tgt:
                with open(f, "rb") as fh:
                    while fh.read(16 << 20):
                        pass
    r, t = resident(tgt)
    print(f"resident {r / 1e9:.2f} / {t / 1e9:.2f} GB ({100 * r / max(t, 1):.1f}%)")
    sys.exit(0 if r >= a.min * t else 1)


if __name__ == "__main__":
    main()
