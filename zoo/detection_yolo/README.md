# Detection: YOLO (ultralytics) Mosaic + RandomPerspective

## Original loader

ultralytics 8.x `data/augment.py`, its own classes in `check.py`. Mosaic(imgsz 640): a
1280 x 1280 canvas (fill 114), centre U[320, 960), four images resized with their long side 640
(load_image) pinned around it, boxes shifted, clipped, zero-area dropped; RandomPerspective(
translate 0.1, scale 0.5, size 640), RandomHSV(0.015, 0.7, 0.4), RandomFlip(0.5): M = T S R C, cv2.warpAffine (border 114), box corners through
M, clipped, box_candidates (w, h > 2, area > 10% of the scaled box, aspect < 100).

## Forebay pipeline

`forebay.Pipeline(plan, forebay.Image()).transform(forebay.ResizeShortestEdge(640, max_size=640), forebay.Pad(multiple_of=640))` (long side
640, top-left), each image's boxes and classes from the dataset (`forebay.Tensor("boxes", role=forebay.Role.BOXES,
belongs_to="image", pad=300)`, `forebay.Tensor("cls", belongs_to="boxes", pad=300)`), `.mosaic(forebay.Mosaic(imgsz=640))` (GPU canvas,
grid_sample warp with cv2's pixel convention, the same box rules), draws keyed by seed and position.

## Check

`python zoo/detection_yolo/check.py YOLO_DIR`, COCO val2017 + LVIS boxes:

| | result |
|---|---|
| mosaic + perspective + RandomHSV + RandomFlip vs ultralytics replayed with Forebay's draws | 0.0006 levels mean |
| kept boxes per image / boxes and classes | identical |
| centre / scale / translation draws | U[320, 960) / U(0.5, 1.5) / 640 x U(0.4, 0.6) |

## Throughput

`python zoo/detection_yolo/prepare.py LVIS_INDEX LVIS_JSON YOLO_DIR`, then `bench.py YOLO_DIR`, compares ultralytics'
own build_yolo_dataset / build_dataloader (default training hyperparameters) with Forebay on the same JPEGs.
[Performance](../../docs/performance/index.md) has the results.

## Differences

- Mosaic partners come from the batch; ultralytics draws them from a buffer of recently loaded images.
- CopyPaste and MixUp, off by default in ultralytics, are not covered.
- RandomHSV ports OpenCV's 8-bit conversion: RGB to HSV is exact on 200k random pixels, HSV to RGB within 1 level on
  0.02% of them.
- Priming renumbers rows, so side tables keyed by row read `forebay.source_rows`.

## Upstream
[ultralytics/ultralytics](https://github.com/ultralytics/ultralytics/tree/3a31e32f2e254a13f86ea274d6331e19d0cb4d47) at commit `3a31e32f2e254a13f86ea274d6331e19d0cb4d47` (v8.4.219, installed).

- The "upstream default" row runs its dataset and dataloader builders, imported.
- Upstream's own machine settings: 8 workers (capped at the CPUs), `prefetch_factor` 4, `cache` off, workers persist. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| image loading and its cache | [`ultralytics/data/base.py`, line 317](https://github.com/ultralytics/ultralytics/blob/3a31e32f2e254a13f86ea274d6331e19d0cb4d47/ultralytics/data/base.py#L317-L376) |
| transforms | [`ultralytics/data/augment.py`, line 2835](https://github.com/ultralytics/ultralytics/blob/3a31e32f2e254a13f86ea274d6331e19d0cb4d47/ultralytics/data/augment.py#L2835-L2916) |
| Albumentations only if installed | [`ultralytics/data/augment.py`, line 2104](https://github.com/ultralytics/ultralytics/blob/3a31e32f2e254a13f86ea274d6331e19d0cb4d47/ultralytics/data/augment.py#L2104-L2198) |
| collate | [`ultralytics/data/dataset.py`, line 457](https://github.com/ultralytics/ultralytics/blob/3a31e32f2e254a13f86ea274d6331e19d0cb4d47/ultralytics/data/dataset.py#L457-L484) |
| `DataLoader` | [`ultralytics/data/build.py`, line 354](https://github.com/ultralytics/ultralytics/blob/3a31e32f2e254a13f86ea274d6331e19d0cb4d47/ultralytics/data/build.py#L354-L394) |
| cache and workers | [`ultralytics/cfg/default.yaml`, line 19](https://github.com/ultralytics/ultralytics/blob/3a31e32f2e254a13f86ea274d6331e19d0cb4d47/ultralytics/cfg/default.yaml#L19-L21) |
| augmentation settings | [`ultralytics/cfg/default.yaml`, line 117](https://github.com/ultralytics/ultralytics/blob/3a31e32f2e254a13f86ea274d6331e19d0cb4d47/ultralytics/cfg/default.yaml#L117-L128) |

Where our loader differs from upstream's:

- without Albumentations: a plain `pip install ultralytics` does not bring it, and it would add blur, gray and CLAHE at p = 0.01
