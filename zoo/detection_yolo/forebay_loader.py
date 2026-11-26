"""forebay: YOLO's training input. The image lane resizes each image with its long side 640
(crop="short_edge", short_edge = max_size = 640: ultralytics load_image), placed top-left; a .map
attaches each image's boxes scaled to it; .mosaic does Mosaic + RandomPerspective (translate 0.1,
scale 0.5; ultralytics defaults) with partners from the batch."""
import json
import os

import numpy as np
import torch

import forebay as fb

S = 640


class Boxes:
    """Map stage: batch["boxes"] (list of [n, 4] xyxy in the resized image), batch["cls"]."""

    def __init__(self, uri, lvis_json):
        meta = json.load(open(os.path.join(uri, "lvis_meta.json")))
        d = json.load(open(lvis_json))
        by = {}
        for a in d["annotations"]:
            by.setdefault(a["image_id"], []).append((a["bbox"], a["category_id"]))
        self.boxes, self.cls = [], []
        for iid in meta["image_id"]:
            bb = by.get(iid, [])
            b = np.asarray([[x, y, x + w, y + h] for (x, y, w, h), _ in bb], np.float64).reshape(-1, 4)
            self.boxes.append(b)
            self.cls.append(np.asarray([c for _, c in bb], np.int64))

    def __call__(self, b):
        rows = np.asarray(b["row"])
        sz = np.asarray(b["image_size"])
        a = self.attrs
        out = dict(b)
        out["boxes"], out["cls"] = [], []
        for j, r in enumerate(rows):
            k = np.array([sz[j][1] / a["width"][r], sz[j][0] / a["height"][r]] * 2)
            out["boxes"].append(self.boxes[r] * k)
            out["cls"].append(self.cls[r])
        return out


def pipeline(uri, lvis_json, batch=16, seed=0, mosaic=True):
    p = (fb.Pipeline(fb.Plan(fb.Dataset(uri), batch=batch, seed=seed))
         .image(crop="short_edge", short_edge=S, max_size=S, size_divisibility=S, flip=False))
    bx = Boxes(uri, lvis_json)
    bx.attrs = p.attributes()
    p = p.map(bx)
    if mosaic:
        p = p.mosaic(fb.Mosaic(imgsz=S))
    return p
