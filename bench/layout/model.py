"""Requests and bytes per sample for blob layouts, under forebay's read scheduler's merging rule.

A layout stores N rows of C columns (each `size` bytes) in groups of G rows: within a group, each column's
values are one contiguous run, the columns one after another. G = 1 is row-major (a row's columns side by
side, as forebay's prime writes today); G = N is fully columnar; values between are row groups with column
chunks (PAX, as Parquet and Lance lay out a row group / write batch).

A step reads `batch` rows drawn as blocks of `block` adjacent rows (forebay.Blocks) and k of the C columns,
in one read_many call: ranges of one object at most `gap` bytes apart merge, up to `max_req` bytes per
request (forebay-io's defaults: 256 KiB and 64 MiB). Output: requests and bytes transferred per sample, and
the over-read (bytes fetched but not needed).

python bench/layout/model.py
"""

import numpy as np

GAP, MAX_REQ = 256 << 10, 64 << 20


def offsets(n: int, c: int, size: int, g: int) -> np.ndarray:
    """Byte offset of (row, column) for N rows, C columns of `size` bytes, in groups of G rows."""
    rows = np.arange(n)[:, None]
    cols = np.arange(c)[None, :]
    group, within = rows // g, rows % g
    rows_in_group = np.minimum(g, n - group * g)
    return group * g * c * size + cols * rows_in_group * size + within * size


def requests(ranges: list[tuple[int, int]], gap: int = GAP, max_req: int = MAX_REQ) -> tuple[int, int]:
    """(requests, bytes fetched) after forebay's coalescing of `ranges` (start, end) in one object."""
    ranges.sort()
    reqs, fetched = 0, 0
    cur_s = cur_e = None
    for s, e in ranges:
        if cur_s is not None and s <= cur_e + gap and max(e, cur_e) - cur_s <= max_req:
            cur_e = max(cur_e, e)
            continue
        if cur_s is not None:
            reqs += 1
            fetched += cur_e - cur_s
        cur_s, cur_e = s, e
    if cur_s is not None:
        reqs += 1
        fetched += cur_e - cur_s
    return reqs, fetched


def step_cost(n, c, size, g, k, batch, block, rng, spread=False):
    off = offsets(n, c, size, g)
    starts = rng.choice(n // block, batch // block, replace=False) * block
    rows = (starts[:, None] + np.arange(block)[None, :]).ravel()
    # The first k columns (adjacent), or k spread evenly over the C (an unread column between read ones).
    cols = np.linspace(0, c - 1, k).round().astype(int) if spread else np.arange(k)
    ranges = [(int(off[r, col]), int(off[r, col]) + size) for r in rows for col in cols]
    return requests(ranges)


def cost(n, c, size, g, k, batch=256, block=64, steps=8, seed=0, spread=False):
    rng = np.random.default_rng(seed)
    r = b = 0
    for _ in range(steps):
        rq, fb = step_cost(n, c, size, g, k, batch, block, rng, spread)
        r, b = r + rq, b + fb
    samples = steps * batch
    need = k * size
    return r / samples, b / samples, b / samples / need


if __name__ == "__main__":
    ROW_BYTES = 128 << 10  # (an ImageNet-like sample: all of a row's columns together)
    N = 1 << 16
    print("per sample: requests, MB fetched, fetched / needed; block 64, batch 256, 128 KiB per row")
    for spread in (False, True):
      print("columns read:", "spread over the C (unread ones between)" if spread else "the first k (adjacent)")
      for c in (2, 8, 32, 1000):
        size = max(1, ROW_BYTES // c)
        for k in sorted({1, max(1, c // 8), c // 2, c - 1, c}):
            if spread and k in (1, c):
                continue
            line = [f"C={c:4d} ({size:6d} B each) read {k:4d}:"]
            for g in (1, 16, 64, 256, 1024, N):
                rq, mb, x = cost(N, c, size, g, k, spread=spread)
                label = "row" if g == 1 else "col" if g == N else f"G{g}"
                line.append(f"{label} {rq:6.3f} req {x:5.2f}x")
            print("  ".join(line))
