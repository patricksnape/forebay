"""Convert an ImageFolder tree to MDS and WebDataset shards holding the original JPEG bytes.

    python -m loadbench.convert_images <imagefolder root> <out dir> [--shard-mb 64] [--only mds|wds]
"""
from __future__ import annotations

import argparse
import os
import random
import tarfile
import io


def samples(root):
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    out = [(os.path.join(root, c, f), i) for i, c in enumerate(classes)
           for f in sorted(os.listdir(os.path.join(root, c)))]
    random.Random(0).shuffle(out)  # mixed classes per shard, as the canonical converters do
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--shard-mb", type=int, default=64)
    ap.add_argument("--only", choices=("mds", "wds"))
    a = ap.parse_args()
    s = samples(a.root)
    if a.only != "wds":
        from streaming import MDSWriter

        with MDSWriter(out=os.path.join(a.out, "mds"), columns={"jpeg": "bytes", "label": "int"},
                       size_limit=a.shard_mb << 20) as w:
            for p, y in s:
                w.write({"jpeg": open(p, "rb").read(), "label": y})
    if a.only == "mds":
        return
    os.makedirs(os.path.join(a.out, "wds"), exist_ok=True)
    shard, size, tf = 0, 0, None
    for i, (p, y) in enumerate(s):
        if tf is None or size > a.shard_mb << 20:
            if tf:
                tf.close()
            tf = tarfile.open(os.path.join(a.out, "wds", f"shard-{shard:05d}.tar"), "w")
            shard, size = shard + 1, 0
        data = open(p, "rb").read()
        for ext, b in (("jpg", data), ("cls", str(y).encode())):
            ti = tarfile.TarInfo(f"{i:08d}.{ext}")
            ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))
        size += len(data)
    tf.close()
    print(f"{len(s)} samples -> {a.out}/mds, {a.out}/wds ({shard} shards)")


if __name__ == "__main__":
    main()
