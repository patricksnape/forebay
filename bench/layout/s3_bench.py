"""Measured: blob layouts on an object store, read the way forebay reads a block-shuffled plan.

Writes N rows of C columns (incompressible bytes) in groups of G rows (G = 1 row-major, G = N columnar, in
between row groups with column chunks; see model.py) to one object per layout, indexes it with
forebay.index.table, then reads steps of `batch` rows (blocks of `block` adjacent rows) of k columns
through forebay's RowSource (the scheduler that every lane uses), several steps in flight. Reports
samples/s, requests and bytes per sample from the scheduler's own counters.

Needs an S3-compatible store (AWS_* credentials in the environment).
python bench/layout/s3_bench.py ENDPOINT s3://BUCKET/PREFIX [--write]
"""

import argparse
import concurrent.futures as cf
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import offsets  # noqa: E402

import forebay  # noqa: E402
from forebay import _forebay, _table  # noqa: E402

ROW_BYTES = 128 << 10
N, BATCH, BLOCK, IN_FLIGHT, STEPS = 8192, 256, 64, 8, 48


def layout_uri(prefix: str, c: int, g: int) -> str:
    return f"{prefix}/C{c}_G{g}"


def write(endpoint: str, prefix: str, c: int, g: int) -> None:
    size = ROW_BYTES // c
    off = offsets(N, c, size, g)
    rng = np.random.default_rng(c * 1000 + g)
    data = rng.integers(0, 256, N * c * size, dtype=np.uint8).tobytes()
    uri = layout_uri(prefix, c, g)
    obj = f"{uri}/data.bin"
    _table.put(obj, data, endpoint)
    cols = {f"c{j}": [(obj, int(off[r, j]), size) for r in range(N)] for j in range(c)}
    cols["label"] = [r % 10 for r in range(N)]
    forebay.index.table(uri, cols, file_columns={f"c{j}": forebay.index.File() for j in range(c)}, endpoint=endpoint)


def stats(src) -> dict[str, float]:
    """The scheduler's request count and bytes (its stats line: "N reads (P parts, X MB), ...")."""
    m = re.match(r"(\d+) reads \((\d+) parts, ([\d.]+) MB\)", src.io_stats())
    assert m, src.io_stats()
    return {"requests": float(m.group(2)), "bytes": float(m.group(3)) * 1e6}


def read(endpoint: str, prefix: str, c: int, g: int, cols: list[str]) -> tuple[float, float, float]:
    src = _forebay.RowSource(layout_uri(prefix, c, g), BATCH, columns=cols, endpoint=endpoint)
    def step(i: int) -> int:
        rng = np.random.default_rng(i)
        starts = rng.choice(N // BLOCK, BATCH // BLOCK, replace=False) * BLOCK
        rows = (starts[:, None] + np.arange(BLOCK)[None, :]).ravel().tolist()
        src.read(rows, cols)
        return len(rows)

    with cf.ThreadPoolExecutor(IN_FLIGHT) as pool:
        list(pool.map(step, range(1000, 1000 + IN_FLIGHT)))  # (warm: connections, the limiter's baseline)
        s0 = stats(src)
        t = time.perf_counter()
        n = sum(pool.map(step, range(STEPS)))
        dt = time.perf_counter() - t
    s1 = stats(src)
    req = (s1.get("requests", 0) - s0.get("requests", 0)) / n
    byt = (s1.get("bytes", 0) - s0.get("bytes", 0)) / n
    return n / dt, req, byt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("endpoint")
    ap.add_argument("prefix")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    cases = {2: [[0], [0, 1]], 8: [[0], [0, 2, 4, 6], list(range(8))]}
    groups = (1, BLOCK, N)
    if a.write:
        for c in cases:
            for g in groups:
                write(a.endpoint, a.prefix, c, g)
                print(f"wrote C={c} G={g}", flush=True)
    for c, subsets in cases.items():
        size = ROW_BYTES // c
        for sub in subsets:
            cols = [f"c{j}" for j in sub]
            line = [f"C={c} ({size // 1024} KiB each) read {len(sub)} {sub}:"]
            runs = {g: [read(a.endpoint, a.prefix, c, g, cols)] for g in groups}
            for _ in range(a.repeats - 1):  # (alternating repeats: the store's load drifts)
                for g in groups:
                    runs[g].append(read(a.endpoint, a.prefix, c, g, cols))
            for g in groups:
                rate = float(np.median([r[0] for r in runs[g]]))
                _, req, byt = runs[g][-1]
                label = "row" if g == 1 else "col" if g == N else f"G{g}"
                line.append(f"{label} {rate:7.0f}/s {req:5.3f} req {byt / (len(sub) * size):4.2f}x")
            print("  ".join(line), flush=True)


if __name__ == "__main__":
    main()
