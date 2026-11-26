"""WFLW for the forebay rows: the images as a forebay Lance dataset (one row per image, JPEG bytes
verbatim) and, from RwSa's training tsv, one unit per face: its image's row, its crop box (the tsv
centre and scale: a square of side 200 x scale, pixel-index centre + 0.5 in continuous coordinates)
and its 98 landmarks (pixel-index coordinates).

    python -m forebay.tools.ingest_images_lance LANCE WFLW_IMAGES --seed 0
    forebay-manifest LANCE --out LANCE/_forebay --blob image --column label --column width --column height
    python zoo/landmarks_rwsa/prepare.py LANCE TRAIN_TSV OUT_DIR   # OUT_DIR/units.npz
"""
import os
import sys

import numpy as np


def main(lance_uri, tsv, out):
    import lance

    src = lance.dataset(lance_uri).to_table(columns=["id", "source"]).to_pydict()
    root = os.path.commonpath(src["source"])
    row = {os.path.relpath(p, root): i for i, p in zip(src["id"], src["source"])}  # (id = row)
    rows, boxes, lmk = [], [], []
    for line in open(tsv):
        f = line.rstrip("\n").split("\t")
        path = f[0].split("rawImages/", 1)[1]
        s, cw, ch = float(f[3]), float(f[4]), float(f[5])
        half = 100.0 * s
        rows.append(row[path])
        boxes.append((cw + 0.5 - half, ch + 0.5 - half, cw + 0.5 + half, ch + 0.5 + half))
        lmk.append(np.array(f[2].split(","), np.float32).reshape(-1, 2))
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, "units.npz"), row=np.array(rows, np.int64), box=np.array(boxes, np.float64),
             lmk=np.stack(lmk))
    print(f"{len(rows)} faces in {len(set(rows))} images -> {out}/units.npz")


if __name__ == "__main__":
    main(*sys.argv[1:4])
