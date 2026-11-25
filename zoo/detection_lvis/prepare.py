"""Build the entry's dataset: COCO val2017 images with LVIS v1 val annotations (the val2017 part of
LVIS val), indexed as files with width / height / orientation, and an annotation set `lvis` with
each image's categories (Tags) and boxes count. Images without LVIS annotations are dropped
(detectron2 filter_empty_annotations).
python zoo/detection_lvis/prepare.py COCO_VAL2017_DIR LVIS_V1_VAL_JSON OUT"""
import collections
import json
import os
import sys

import forebay as fb
from forebay.tools.index_files import File, index_table


def build(coco_dir, lvis_json, out):
    d = json.load(open(lvis_json))
    have = set(os.listdir(coco_dir))
    by_img = collections.defaultdict(list)
    for a in d["annotations"]:
        by_img[a["image_id"]].append(a["category_id"])
    rows, cats = [], []
    for im in d["images"]:
        name = im["coco_url"].rsplit("/", 1)[-1]
        if name not in have or not by_img.get(im["id"]):
            continue
        w, h = im["width"], im["height"]
        rows.append({"image": os.path.join(coco_dir, name), "width": w, "height": h,
                     "orient": "landscape" if w > h else "portrait", "image_id": im["id"]})
        cats.append(sorted(set(by_img[im["id"]])))
    os.makedirs(out, exist_ok=True)
    index_table(out, rows, files={"image": File()})
    ann = fb.annotate(fb.Dataset(out), "lvis")
    ann.from_table({"image": [r["image"] for r in rows], "cats": [",".join(map(str, c)) for c in cats]},
                   on="image", columns={"cats": fb.Tags()})
    ann.commit()
    freq = {c["id"]: c["frequency"] for c in d["categories"]}
    json.dump({"cats": cats, "freq": freq, "image_id": [r["image_id"] for r in rows]},
              open(os.path.join(out, "lvis_meta.json"), "w"))
    return len(rows)


if __name__ == "__main__":
    print("images:", build(*sys.argv[1:4]))
