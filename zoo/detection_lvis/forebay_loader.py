"""LVIS detection with detectron2's repeat-factor sampling and aspect grouping,
loaded with forebay.

`forebay.RepeatFactor` weights each image by the largest repeat factor of its
LVIS categories, as detectron2 does, and `forebay.Homogeneous` gives each batch
one orientation, like detectron2's AspectRatioGroupedDataset. The rule needs a
window plan.
"""

import forebay


def pipeline(
    uri: str, batch: int, thresh: float = 0.001, seed: int = 0
) -> forebay.Pipeline:
    plan = forebay.Plan(
        forebay.Dataset(uri),
        global_batch_size=batch,
        seed=seed,
        weights=forebay.RepeatFactor("cats", thresh=thresh),
        rule=forebay.Homogeneous("orient"),
        window=forebay.StorageWindow(reuse=8, pool_mb=128, block_mb=8),
    )
    return forebay.Pipeline(plan).image().transform(forebay.Resize((512, 512)))


def train_pipeline(
    uri: str, batch: int, thresh: float = 0.001, seed: int = 0
) -> forebay.Pipeline:
    """Add detectron2's training input to the sampling.

    Each image's short side is resized to a length drawn from 640..800 in steps
    of 32, with the long side at most 1333, and the image is flipped at random.
    Each batch is padded to its largest image, rounded up to 32.
    `batch["image_size"]` holds each image's (h, w).
    """
    plan = forebay.Plan(
        forebay.Dataset(uri),
        global_batch_size=batch,
        seed=seed,
        weights=forebay.RepeatFactor("cats", thresh=thresh),
        rule=forebay.Homogeneous("orient"),
        window=forebay.StorageWindow(reuse=8, pool_mb=128, block_mb=8),
    )
    return (
        forebay.Pipeline(plan)
        .image()
        .transform(
            forebay.ResizeShortestEdge(
                tuple(range(640, 801, 32)), max_size=1333, divisibility=32
            ),
            forebay.HFlip(),
        )
    )


class Instances:
    """Map stage that moves each image's LVIS instances with it.

    It follows detectron2's transform_instance_annotations: the instances are
    resized with the image and mirrored in x when it was flipped, using
    `batch["crop"]` and `batch["flip"]`. It adds, in output pixels:

    - `batch["boxes"]`: a list of [n, 4] xyxy boxes per image;
    - `batch["classes"]`: a list of [n] category ids per image;
    - `batch["polygons"]`: per image, a list per instance of [k, 2] vertex
      arrays.

    The annotations are looked up by source row (`forebay.source_rows`).
    """

    def __init__(self, uri: str, lvis_json: str) -> None:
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
            boxes = np.asarray(
                [
                    [x, y, x + w, y + h]
                    for x, y, w, h in (a["bbox"] for a in anns)
                ],
                np.float64,
            ).reshape(-1, 4)
            polys = [
                [
                    np.asarray(s, np.float64).reshape(-1, 2)
                    for s in a["segmentation"]
                ]
                for a in anns
            ]
            self.items.append(
                (
                    boxes,
                    np.asarray([a["category_id"] for a in anns], np.int64),
                    polys,
                )
            )
        # instances_pipeline sets this to the map from the pipeline's rows to
        # source rows.
        self.src = None

    def __call__(self, b: forebay.Batch) -> forebay.Batch:
        import numpy as np

        rows = self.src[b["row"]]
        crop, flip = np.asarray(b["crop"]), np.asarray(b["flip"])
        oh, ow = b["image"].shape[-2:]
        out = dict(b)
        out["boxes"], out["classes"], out["polygons"] = [], [], []
        for j, r in enumerate(rows):
            boxes, cls, polys = self.items[r]
            out["boxes"].append(
                forebay.geometric.crop_boxes(boxes, crop[j], (oh, ow), flip[j])
            )
            out["classes"].append(cls)
            out["polygons"].append(
                [
                    [
                        forebay.geometric.crop_points(
                            p,
                            crop[j],
                            (oh, ow),
                            forebay.Coords.CONTINUOUS,
                            flip[j],
                        )
                        for p in inst
                    ]
                    for inst in polys
                ]
            )
        return out


def instances_pipeline(
    uri: str, lvis_json: str, batch: int, thresh: float = 0.001, seed: int = 0
) -> forebay.Pipeline:
    """Add each image's instances (boxes, classes and polygon masks) to
    `train_pipeline`."""
    p = train_pipeline(uri, batch, thresh, seed)
    ins = Instances(uri, lvis_json)
    ins.src = forebay.source_rows(p)
    return p.map(ins)
