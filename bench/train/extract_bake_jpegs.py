"""N random JPEGs of a forebay prime (its media files, data/*.arrow, column 'image') as files, for the engine
benchmark. A blob that several rows share is stored once and is null in its later uses; those rows are skipped.

  python bench/train/extract_bake_jpegs.py PRIME_DIR OUT [--n 2048] [--column image]"""
import argparse
import glob
import os
import random

import pyarrow.ipc as ipc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prime")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--column", default="image")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.prime, "data", "*.arrow")))
    if not files:
        raise SystemExit(f"{a.prime}: no primed media (data/*.arrow)")
    blobs = []   # (file, batch, index) of every stored blob
    for f in files:
        r = ipc.open_file(f)
        for b in range(r.num_record_batches):
            col = r.get_batch(b).column(a.column)
            blobs += [(f, b, i) for i in range(len(col)) if col[i].is_valid]
    pick = sorted(random.Random(0).sample(range(len(blobs)), a.n))
    os.makedirs(a.out, exist_ok=True)
    total = 0
    for k in pick:
        f, b, i = blobs[k]
        data = ipc.open_file(f).get_batch(b).column(a.column)[i].as_py()
        total += len(data)
        with open(os.path.join(a.out, f"{k:07d}.jpg"), "wb") as fh:
            fh.write(data)
    print(f"{a.n} JPEGs, {total / a.n / 1e3:.1f} KB each", flush=True)


if __name__ == "__main__":
    main()
