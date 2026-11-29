# Detection: YOLO (ultralytics) Mosaic + RandomPerspective

## What the canonical loader does
ultralytics 8.x `data/augment.py` (its own classes, driven from `check.py`).

- `Mosaic(imgsz=640)`: a 1280 x 1280 canvas (fill 114), centre drawn from U[320, 960), four images resized with their long side 640 (`load_image`) pinned around the centre; boxes shifted, clipped, zero-area boxes dropped.
- `RandomPerspective(translate=0.1, scale=0.5, size=640)`: `M = T S R C`, `cv2.warpAffine` (border 114), box corners through `M`, clipped, `box_candidates` (w, h > 2, area > 10% of the scaled box, aspect < 100).
- `RandomHSV(0.015, 0.7, 0.4)` and `RandomFlip(0.5)`.

## The forebay pipeline
```python
--8<-- "zoo/detection_yolo/forebay_loader.py"
```

- [`Pipeline.image`][forebay.Pipeline.image] with `crop=forebay.Crop.SHORT_EDGE`, `short_edge=max_size=640` resizes each image with its long side 640 and places it top-left (ultralytics `load_image`).
- A [`Pipeline.map`][forebay.Pipeline.map] stage attaches each image's boxes, scaled to the resized image. It is keyed by the source dataset's rows via [`forebay.source_rows`][forebay.source_rows], so it still works after a bake renumbers rows.
- [`Pipeline.mosaic`][forebay.Pipeline.mosaic] with [`forebay.Mosaic(imgsz=640)`][forebay.Mosaic] composes the canvas on the GPU, warps with cv2's pixel convention, applies the same box rules, and does RandomHSV (OpenCV's 8-bit HSV conversion ported, per-image LUTs as ultralytics) and the flip. Draws are keyed by seed and position. Mosaic partners come from the batch.

## Checked against the canonical loader
`python zoo/detection_yolo/check.py LVIS_INDEX lvis_v1_val.json` (COCO val2017 images with LVIS boxes).

| | result |
|---|---|
| mosaic + perspective + RandomHSV + RandomFlip vs ultralytics replayed with forebay's draws | 0.0006 levels mean |
| kept boxes per image / boxes and classes | identical |
| centre / scale / translation draws | U[320, 960) / U(0.5, 1.5) / 640 x U(0.4, 0.6) |

## Throughput
LVIS val2017, imgsz 640, batch 16; `python zoo/detection_yolo/prepare.py LVIS_INDEX LVIS_JSON YOLO_DIR`, then `bench.py LVIS_INDEX LVIS_JSON YOLO_DIR`. Measured on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads), data in the page cache, samples/s in steady state (median of alternating runs). "As-is" is forebay on the data as it is (indexed in place, default settings); "baked + tuned" is forebay on data prepared with [`bake_for`][forebay.bake_for] and settings from [`tune`][forebay.tune]. Method: [Performance](../performance/index.md).

| canonical (ultralytics YOLODataset, 4 workers, default training hyperparameters) | as-is | baked + tuned |
|---|---|---|
| 416/s | 2,890/s (x6.9; CPU JPEG decode bound) | 4,179/s (x10.1; FBZC at 640, GPU decode) |

Baked, the loader is bound by the GPU (mosaic and resize), then the consumer thread.

## Caveats
- CopyPaste and MixUp (ultralytics default 0) are not implemented.
- Mosaic partners are drawn from the current batch; ultralytics draws them from a buffer of recently loaded images.
