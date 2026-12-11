"""Run a benchmark with its data cold: evict the data from the page cache, then cap how much of it may be cached.

    python bench/cold.py --evict DATA [--evict DATA ...] --memory 6G -- python bench/x.py ...

1. Every file under each `--evict` path leaves the page cache (posix_fadvise(DONTNEED): clean pages, no root).
   Pages that another, uncapped process cached would otherwise be hits.
2. The command runs in its own `systemd-run --user` unit with MemoryMax=`--memory` and no swap. The page cache
   counts against the unit's memory, so the unit can keep about MemoryMax minus its own memory of the data in
   cache: re-reads past that go to the disk, as they would for a dataset larger than RAM. Set `--memory` to the
   process's own peak (a warm run's "Memory peak", which this tool prints) plus the cache you allow.

Linux with systemd only. The command's output streams through; its exit code is this tool's.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys


def evict(root: str) -> tuple[int, int]:
    """Drop every file under `root` from the page cache; return (files, bytes)."""
    n = size = 0
    paths = [root] if os.path.isfile(root) else (os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs)
    for p in paths:
        try:
            fd = os.open(p, os.O_RDONLY)
        except OSError:
            continue
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            size += os.fstat(fd).st_size
            n += 1
        finally:
            os.close(fd)
    return n, size


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--evict", action="append", default=[], help="a file or directory to drop from the page cache")
    ap.add_argument("--memory", required=True, help="the unit's MemoryMax: the process's own peak + the cache allowed")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- the command")
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("no command (put it after --)")
    for root in a.evict:
        n, size = evict(root)
        print(f"evicted {n} files ({size / 1e9:.1f} GB) under {root}", file=sys.stderr)
    env = [f"--setenv={k}={v}" for k, v in os.environ.items() if "\n" not in v]
    unit = ["systemd-run", "--user", "--wait", "--collect", "--pipe", f"--working-directory={os.getcwd()}",
            "-p", f"MemoryMax={a.memory}", "-p", "MemorySwapMax=0", *env, *cmd]
    return subprocess.run(unit).returncode


if __name__ == "__main__":
    sys.exit(main())
