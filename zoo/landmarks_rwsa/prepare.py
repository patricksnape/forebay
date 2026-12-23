"""WFLW for the forebay rows: the images as a forebay dataset (one row per image, JPEG bytes verbatim) and, from
RwSa's training tsv, one region per face: its image's row, its crop box (the tsv centre and scale: a square of side
200 x scale, pixel-index centre + 0.5 in continuous coordinates) and its 98 landmarks (pixel-index coordinates).

    python -m forebay.tools.ingest_images DATASET WFLW_IMAGES --seed 0
    python zoo/landmarks_rwsa/prepare.py DATASET TRAIN_TSV OUT_DIR   # OUT_DIR/units.npz
    python zoo/landmarks_rwsa/prepare.py --faces DATASET OUT_DIR   # the faces as an annotation set of DATASET

The faces are the annotation set `faces` of DATASET (a new manifest version; the images stay where they are): each
region's row and box `box_x0 .. box_y1`, in units.npz order. The landmarks stay in units.npz, by region.
"""
import os
import sys

import numpy as np


def main(uri, tsv, out):
    import forebay

    _, sources = forebay.row_keys(forebay.Dataset(uri), "source")  # (in row order)
    root = os.path.commonpath(sources)
    row = {os.path.relpath(p, root): i for i, p in enumerate(sources)}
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


def faces(uri, out):
    """Write the faces of `out`/units.npz as the region set `faces` of the dataset `uri` (indexing the Lance dataset
    for forebay first when it has no manifest); what exists is kept."""
    import forebay

    if not os.path.exists(os.path.join(uri, "_forebay")):
        forebay.index.lance(uri, uri)
    ds = forebay.Dataset(uri)
    if "faces" not in forebay.annotations.list_annotations(ds):
        u = np.load(os.path.join(out, "units.npz"))
        keys = forebay.row_keys(ds)
        ann = forebay.annotations.annotate(ds, "faces")
        ann.from_table({"key": [keys[r] for r in u["row"]],
                        **{c: u["box"][:, i].tolist() for i, c in enumerate(forebay.units.box_columns("box"))}},
                       on="key", box="box")
        ann.commit()


if __name__ == "__main__":
    if sys.argv[1] == "--faces":
        faces(*sys.argv[2:4])
    else:
        main(*sys.argv[1:4])
