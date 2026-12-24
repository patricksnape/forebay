"""ImageNet: today's prime (Lance blob table, row-major) vs the priming skeleton (Arrow media files, row groups).

Primes one pipeline both ways (same plan, same JPEG transcode), then measures samples/s of the primed pipeline on
each, with item reads and with block reads, alternating the two layouts across repeats. Local (page cache) by
default; with an s3:// OUT prefix both primed datasets are written to and read from the store.

python bench/layout/prime_vs_bake.py SOURCE OUT_PREFIX [--endpoint URL] [--repeats 3] [--batches 150]
"""

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "zoo"))
import _bench  # noqa: E402

import forebay  # noqa: E402
from forebay.priming import primed_pipeline  # noqa: E402

GROUP = 64


def pipeline(src: str, endpoint: str | None) -> forebay.Pipeline:
    plan = forebay.Plan(forebay.Dataset(src, endpoint=endpoint) if endpoint else forebay.Dataset(src),
                        global_batch_size=256, seed=0, shuffle=forebay.Blocks(GROUP, 16))
    return forebay.Pipeline(plan, forebay.Image()).transform(forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize())


def rate(p: forebay.Pipeline, batches: int, warm: int = 10) -> float:
    it = p.to_torch("cuda:0").steps()
    import torch

    n, t = 0, None
    for step, b in it:
        if step == warm:
            torch.cuda.synchronize()
            t, n = time.perf_counter(), 0
        elif step > warm:
            n += len(b["row"])
        if step == warm + batches:
            break
    torch.cuda.synchronize()
    it.close()
    return n / (time.perf_counter() - t)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("out")
    ap.add_argument("--endpoint")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--batches", type=int, default=150)
    a = ap.parse_args()
    pipe = pipeline(a.source, a.endpoint)
    outs = {"prime (Lance, row-major)": f"{a.out}/lance", f"prime (Arrow, groups of {GROUP})": f"{a.out}/arrow",
            f"prime (Arrow, groups of {GROUP}, 256 MB files)": f"{a.out}/arrow256"}
    kw = {"endpoint": a.endpoint} if a.endpoint else {}
    for name, out in outs.items():
        if not _exists(out, a.endpoint):
            t = time.perf_counter()
            extra = ({} if "Lance" in name else
                     {"_group_rows": GROUP, **({"_file_mb": 256} if "256 MB" in name else {})})
            rep = forebay.priming.prime_for(pipe, out, codec=forebay.Codec.JPEG, **kw, **extra)
            print(f"{name}: primed {rep.out_bytes / 1e9:.2f} GB in {time.perf_counter() - t:.0f} s", flush=True)
    if not a.out.startswith("s3://"):
        _bench.warm(*outs.values())
    runs: dict[tuple[str, str], list[float]] = {}
    for _ in range(a.repeats):
        for reads in (forebay.Reads.ITEMS, forebay.Reads.BLOCKS):
            for name, out in outs.items():
                p = primed_pipeline(pipe, out, codec=forebay.Codec.JPEG, reads=reads, **kw)
                runs.setdefault((name, reads.value), []).append(rate(p, a.batches))
    for (name, reads), v in runs.items():
        print(f"{name:46s} {reads:6s} {np.median(v):8.0f} samples/s  runs {np.round(v).astype(int).tolist()}")


def _exists(out: str, endpoint: str | None) -> bool:
    """Whether OUT already holds a primed dataset (its manifest)."""
    if not out.startswith("s3://"):
        return os.path.exists(os.path.join(out, "_forebay"))
    from forebay import _table

    try:
        return bool(_table.listing(out.rstrip("/") + "/_forebay", endpoint))
    except (FileNotFoundError, OSError):
        return False


if __name__ == "__main__":
    main()
