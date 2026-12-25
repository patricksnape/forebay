"""YOLO's training input (ultralytics Mosaic + RandomPerspective), loaded with
forebay.

The dataset holds each image's boxes and classes (prepare.py). The image engine
resizes each image with its long side at 640 and places it at the top left, as
ultralytics' load_image does; the boxes belong to the image, so they move with
it. `.mosaic` does Mosaic and RandomPerspective with ultralytics' defaults
(translate 0.1, scale 0.5), taking the mosaic partners from the batch.
"""

import forebay

S = 640
# The most boxes an image can have: one with more stops the run.
MAX_BOXES = 300


def pipeline(
    dataset_dir: str, batch: int = 16, seed: int = 0, mosaic: bool = True
) -> forebay.Pipeline:
    dataset = forebay.Dataset(dataset_dir)
    p = forebay.Pipeline(
        forebay.Plan(dataset, global_batch_size=batch, seed=seed),
        forebay.Image(),
        forebay.Tensor(
            "boxes",
            role=forebay.Role.BOXES,
            belongs_to="image",
            pad=MAX_BOXES,
        ),
        forebay.Tensor("cls", belongs_to="boxes", pad=MAX_BOXES),
    ).transform(
        forebay.ResizeShortestEdge(S, max_size=S), forebay.Pad(multiple_of=S)
    )
    if mosaic:
        p = p.mosaic(forebay.Mosaic(imgsz=S))
    return p
