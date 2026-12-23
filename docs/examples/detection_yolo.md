# Detection: YOLO (ultralytics) Mosaic + RandomPerspective

## What the canonical loader does
The canonical loader is ultralytics 8.x `data/augment.py`, whose own classes `check.py` drives.

- `Mosaic(imgsz=640)` builds a 1280 x 1280 canvas filled with 114 and draws its centre from U[320, 960). It resizes four images with their long side at 640 (`load_image`) and pins them around the centre. Boxes are shifted and clipped, and zero-area boxes are dropped.
- `RandomPerspective(translate=0.1, scale=0.5, size=640)` composes `M = T S R C` and warps with `cv2.warpAffine` (border 114). It maps box corners through `M` and clips them. `box_candidates` then keeps boxes with w and h > 2, area > 10% of the scaled box and aspect < 100.
- `RandomHSV(0.015, 0.7, 0.4)` and `RandomFlip(0.5)` follow.

## The Forebay pipeline
```python
--8<-- "zoo/detection_yolo/forebay_loader.py"
```

- [`forebay.Image`][forebay.Image] with `ResizeShortestEdge` resizes each image with its long side at 640 and places it at the top left, as ultralytics' `load_image` does.
- The dataset stores each image's boxes and classes, which `prepare.py` writes with [`forebay.index.table`][forebay.index.table]. [`forebay.Tensor`][forebay.Tensor] delivers them padded to 300 per image (the images have at most 294), with their number in `batch["boxes_len"]`. The boxes belong to the image, so the resize scales them too; the classes belong to the boxes, so the mosaic keeps both in step.
- [`Pipeline.mosaic`][forebay.Pipeline.mosaic] with [`forebay.Mosaic`][forebay.Mosaic] composes the canvas on the GPU, warps with cv2's pixel convention and applies the same box rules. It also does RandomHSV, with OpenCV's 8-bit HSV conversion ported and per-image LUTs as in ultralytics, and the flip. Draws are keyed by seed and position, and mosaic partners come from the batch.

## Checked against the canonical loader
`python zoo/detection_yolo/check.py YOLO_DIR` runs the check on COCO val2017 images with LVIS boxes.

| | result |
|---|---|
| mosaic + perspective + RandomHSV + RandomFlip vs ultralytics replayed with Forebay's draws | 0.0006 levels mean |
| kept boxes per image / boxes and classes | identical |
| centre / scale / translation draws | U[320, 960) / U(0.5, 1.5) / 640 x U(0.4, 0.6) |

## Throughput
The workload is LVIS val2017 at imgsz 640 and batch 16. Prepare it with `python zoo/detection_yolo/prepare.py LVIS_INDEX LVIS_JSON YOLO_DIR`, then run `bench.py YOLO_DIR`. Figures are samples/s in steady state, the median of alternating runs, on an A100-SXM4-80GB with 16 CPU cores and 64 GiB of RAM (Modal) and the data in the page cache. "As-is" is Forebay on the data as it is, indexed in place with default settings. "Primed + tuned" is Forebay on data prepared with [`prime_for`][forebay.priming.prime_for], with settings from [`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

The Forebay rows were measured with a loader that attached the boxes in a `Pipeline.map`, not with the one above.

| loader | rate | vs canonical | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| ultralytics YOLODataset (workers 12) | 1,167/s |  | 2.4 GB | 0.0 GB | 0.92 s |
| Forebay (`forebay.Image` + mosaic kernel) | 2,363/s | x2.0 | 0.1 GB | 0.1 GB | 0.09 s |
| Forebay primed + tuned | 6,266/s | x5.4 | 0.4 GB | 0.2 GB | 0.09 s |

As-is, neither the cores (6 of 16) nor the GPU (18%) is busy, so decode is not the limit; the limiting stage has not been identified. Primed, the GPU sets the pace (90% busy on mosaic and resize).

## Caveats
- CopyPaste and MixUp are not implemented. Both default to 0 in ultralytics.
- Mosaic partners are drawn from the current batch. ultralytics draws them from a buffer of recently loaded images.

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
