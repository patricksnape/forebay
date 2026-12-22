"""The LVIS images for both loaders. forebay's dataset, OUT/index: each image's file, its boxes (xyxy pixels) and their
LVIS category ids. ultralytics' layout, for the canonical row:
OUT/images/train/<file>.jpg (symlinks to the same JPEGs forebay reads) and OUT/labels/train/<file>.txt
(YOLO format: class cx cy w h, normalised; LVIS category ids 1..1203 as classes 0..1202).
python zoo/detection_yolo/prepare.py LVIS_INDEX LVIS_V1_VAL_JSON OUT"""
import json
import os
import sys

import numpy as np

import forebay

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import _bench  # noqa: E402


def main(uri, lvis_json, out):
    meta = json.load(open(os.path.join(uri, "lvis_meta.json")))
    d = json.load(open(lvis_json))
    size = {im["id"]: (im["width"], im["height"]) for im in d["images"]}
    by = {}
    for a in d["annotations"]:
        by.setdefault(a["image_id"], []).append((a["bbox"], a["category_id"]))
    paths = _bench.source_paths(uri)
    rows = {"image": paths, "boxes": [], "cls": []}
    for iid in meta["image_id"]:
        boxes = [[x, y, x + w, y + h] for (x, y, w, h), _ in by.get(iid, [])]
        rows["boxes"].append(np.asarray(boxes, np.float32).reshape(-1, 4))
        rows["cls"].append(np.asarray([c for _, c in by.get(iid, [])], np.int64))
    forebay.index.table(os.path.join(out, "index"), rows, file_columns={"image": forebay.index.File()})
    os.makedirs(os.path.join(out, "images", "train"), exist_ok=True)
    os.makedirs(os.path.join(out, "labels", "train"), exist_ok=True)
    for iid, p in zip(meta["image_id"], paths):
        name = os.path.splitext(os.path.basename(p))[0]
        link = os.path.join(out, "images", "train", name + ".jpg")
        if not os.path.lexists(link):
            os.symlink(p, link)
        w, h = size[iid]
        with open(os.path.join(out, "labels", "train", name + ".txt"), "w") as f:
            for (x, y, bw, bh), c in by.get(iid, []):
                if bw > 0 and bh > 0:
                    f.write(f"{c - 1} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}\n")
    json.dump({"nc": 1203}, open(os.path.join(out, "data.json"), "w"))
    print(f"{len(paths)} images -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
