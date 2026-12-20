"""YOLO's training input (ultralytics Mosaic + RandomPerspective), loaded with
forebay.

The image engine resizes each image with its long side at 640 and places it at the
top left, as ultralytics' load_image does. A map stage attaches each image's
boxes, scaled to the resized image, and declares them the image's boxes (their
classes a companion). `.mosaic` finds them by role, then does Mosaic and
RandomPerspective with ultralytics' defaults (translate 0.1, scale 0.5), taking
the mosaic partners from the batch.
"""

import json
import os

import numpy as np

import forebay

S = 640


class Boxes:
    """Map stage that adds each image's boxes and classes.

    It adds `batch["boxes"]` (a list of [n, 4] xyxy boxes in the resized image)
    and `batch["cls"]`. The boxes are looked up by the source dataset's rows
    (`forebay.source_rows`), because a primed dataset reorders rows. They are
    scaled by the source image's own size, because a primed dataset may have
    downscaled the image.
    """

    def __init__(self, uri: str, lvis_json: str) -> None:
        meta = json.load(open(os.path.join(uri, "lvis_meta.json")))
        d = json.load(open(lvis_json))
        size = {im["id"]: (im["width"], im["height"]) for im in d["images"]}
        by = {}
        for a in d["annotations"]:
            by.setdefault(a["image_id"], []).append(
                (a["bbox"], a["category_id"])
            )
        self.boxes, self.cls, self.size = [], [], []
        for iid in meta["image_id"]:
            bb = by.get(iid, [])
            b = np.asarray(
                [[x, y, x + w, y + h] for (x, y, w, h), _ in bb], np.float64
            ).reshape(-1, 4)
            self.boxes.append(b)
            self.cls.append(np.asarray([c for _, c in bb], np.int64))
            self.size.append(size[iid])
        # pipeline sets this to the map from the pipeline's rows to source rows.
        self.src = None

    def __call__(self, b: forebay.Batch) -> forebay.Batch:
        rows = self.src[b["row"]]
        sz = np.asarray(b["image_size"])
        out = dict(b)
        out["boxes"], out["cls"] = [], []
        for j, r in enumerate(rows):
            w, h = self.size[r]
            k = np.array([sz[j][1] / w, sz[j][0] / h] * 2)
            out["boxes"].append(self.boxes[r] * k)
            out["cls"].append(self.cls[r])
        return out


def pipeline(
    uri: str,
    lvis_json: str,
    batch: int = 16,
    seed: int = 0,
    mosaic: bool = True,
) -> forebay.Pipeline:
    p = forebay.Pipeline(
        forebay.Plan(forebay.Dataset(uri), global_batch_size=batch, seed=seed),
        forebay.Image(),
    ).transform(forebay.ResizeShortestEdge(S, max_size=S, divisibility=S))
    bx = Boxes(uri, lvis_json)
    bx.src = forebay.source_rows(p)
    p = p.map(
        bx,
        targets={
            "boxes": forebay.Target(forebay.Role.BOXES, belongs_to="image"),
            "cls": forebay.Target(belongs_to="boxes"),
        },
    )
    if mosaic:
        p = p.mosaic(forebay.Mosaic(imgsz=S))
    return p
