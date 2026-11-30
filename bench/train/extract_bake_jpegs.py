"""N random JPEGs of a forebay prime (blobs.lance, column 'data') as files, for the engine benchmark.

  python bench/train/extract_bake_jpegs.py BAKE_DIR OUT [--n 2048]"""
import argparse
import os
import random

import lance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prime")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=2048)
    a = ap.parse_args()
    ds = lance.dataset(os.path.join(a.prime, "blobs.lance"))
    rows = sorted(random.Random(0).sample(range(ds.count_rows()), a.n))
    os.makedirs(a.out, exist_ok=True)
    total = 0
    for i, f in zip(rows, ds.take_blobs("data", indices=rows)):
        b = f.read()
        total += len(b)
        with open(os.path.join(a.out, f"{i:07d}.jpg"), "wb") as fh:
            fh.write(b)
    print(f"{a.n} JPEGs, {total / a.n / 1e3:.1f} KB each", flush=True)


if __name__ == "__main__":
    main()
