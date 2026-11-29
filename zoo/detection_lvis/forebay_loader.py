"""forebay: RepeatFactor over the image's LVIS categories (tags: max over them, as detectron2),
Homogeneous over orientation (AspectRatioGroupedDataset), on a window plan."""
import forebay


def pipeline(uri: str, batch: int, thresh: float = 0.001, seed: int = 0):
    plan = forebay.Plan(forebay.Dataset(uri), batch=batch, seed=seed, weights=forebay.RepeatFactor("cats", thresh=thresh),
                   rule=forebay.Homogeneous("orient"), window=forebay.Window(reuse=8, pool_mb=128, block_mb=8))
    return forebay.Pipeline(plan).image(size=(512, 512), crop=forebay.Crop.NONE)


def train_pipeline(uri: str, batch: int, thresh: float = 0.001, seed: int = 0):
    """detectron2's train input on top: ResizeShortestEdge((640..800 step 32), max_size 1333) + flip,
    each batch padded to its largest image rounded up to 32 (batch["image_size"]: each (h, w))."""
    plan = forebay.Plan(forebay.Dataset(uri), batch=batch, seed=seed, weights=forebay.RepeatFactor("cats", thresh=thresh),
                   rule=forebay.Homogeneous("orient"), window=forebay.Window(reuse=8, pool_mb=128, block_mb=8))
    return forebay.Pipeline(plan).image(crop=forebay.Crop.SHORT_EDGE, short_edge=tuple(range(640, 801, 32)), max_size=1333,
                                   size_divisibility=32, flip=True)


class Instances:
    """Map stage: each image's LVIS instances moved with it (detectron2 transform_instance_annotations:
    the resize, and a flip mirroring x): batch["boxes"] (list of [n, 4] xyxy), batch["classes"] (list
    of [n] category ids), batch["polygons"] (list per image of per-instance lists of [k, 2] vertices),
    in output pixels, from batch["crop"] / batch["flip"]. Keyed by the source rows (forebay.source_rows)."""

    def __init__(self, uri, lvis_json):
        import json
        import os

        import numpy as np

        meta = json.load(open(os.path.join(uri, "lvis_meta.json")))
        d = json.load(open(lvis_json))
        by = {}
        for a in d["annotations"]:
            by.setdefault(a["image_id"], []).append(a)
        self.items = []
        for iid in meta["image_id"]:
            anns = by.get(iid, [])
            boxes = np.asarray([[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in anns)], np.float64).reshape(-1, 4)
            polys = [[np.asarray(s, np.float64).reshape(-1, 2) for s in a["segmentation"]] for a in anns]
            self.items.append((boxes, np.asarray([a["category_id"] for a in anns], np.int64), polys))
        self.src = None  # (set by instances_pipeline: rows -> source rows)

    def __call__(self, b):
        import numpy as np

        rows = self.src[np.asarray(b["row"])]
        crop, flip = np.asarray(b["crop"]), np.asarray(b["flip"])
        oh, ow = b["image"].shape[-2:]
        out = dict(b)
        out["boxes"], out["classes"], out["polygons"] = [], [], []
        for j, r in enumerate(rows):
            boxes, cls, polys = self.items[r]
            out["boxes"].append(forebay.geometric.crop_boxes(boxes, crop[j], (oh, ow), flip[j]))
            out["classes"].append(cls)
            out["polygons"].append([[forebay.geometric.crop_points(p, crop[j], (oh, ow), "continuous", flip[j]) for p in inst]
                                    for inst in polys])
        return out


def instances_pipeline(uri: str, lvis_json: str, batch: int, thresh: float = 0.001, seed: int = 0):
    """train_pipeline + each image's instances (boxes, classes, polygon masks) in output pixels."""
    p = train_pipeline(uri, batch, thresh, seed)
    ins = Instances(uri, lvis_json)
    ins.src = forebay.source_rows(p)
    return p.map(ins)
