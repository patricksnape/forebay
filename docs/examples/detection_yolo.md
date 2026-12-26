# Apply YOLO mosaic augmentation { #detection-yolo-ultralytics-mosaic-randomperspective }

A mosaic joins four training images into one, so the model sees more objects at more
scales in every sample. The boxes have to move with their images, and some fall outside
the result. This example reproduces the Ultralytics YOLO version on the GPU.

## What the original loader does { #what-the-canonical-loader-does }

The original is `data/augment.py` from ultralytics 8.x. `check.py` runs its own classes.

1. **`Mosaic(imgsz=640)`** starts from a 1280 x 1280 canvas filled with the value 114. It
   draws the centre of the mosaic from U[320, 960). `load_image` resizes four images so
   that the long side is 640, and the mosaic places them around the centre. Boxes are
   shifted and clipped, and boxes with no area left are dropped.
2. **`RandomPerspective(translate=0.1, scale=0.5, size=640)`** composes the matrix
   `M = T S R C` and warps the canvas with `cv2.warpAffine`, with a border of 114. It
   moves the corners of each box through `M` and clips them. `box_candidates` keeps the
   boxes that are more than 2 pixels wide and tall, have more than 10% of their scaled
   area left, and have an aspect ratio below 100.
3. **`RandomHSV(0.015, 0.7, 0.4)`** and **`RandomFlip(0.5)`** follow.

## The Forebay pipeline

Prepare the data from an index of LVIS val2017 (see [the LVIS
example](detection_lvis.md)).

```sh
python zoo/detection_yolo/prepare.py LVIS_INDEX LVIS_JSON YOLO_DIR
```

It uses [`forebay.index.table`][forebay.index.table] to store the boxes and classes of
each image in the dataset.

```python
--8<-- "zoo/detection_yolo/forebay_loader.py"
```

Look at how the sources refer to one another. The boxes belong to the image, so resizing
the image scales them too. The classes belong to the boxes, so when the mosaic drops a
box, it drops its class as well.

[`forebay.Tensor`][forebay.Tensor] pads both to 300 entries per image, and
`batch["boxes_len"]` counts the real ones. The most any image here has is 294. An image
with more than `pad` boxes would stop the run.

`ResizeShortestEdge` with the same value for both sides gives a long side of 640. Each
image sits at the top left, as in `load_image`.

[`Pipeline.mosaic`][forebay.Pipeline.mosaic] with [`forebay.Mosaic`][forebay.Mosaic] does
all three steps on the GPU. It uses OpenCV's pixel convention for the warp and the same
rules for the boxes. RandomHSV uses a port of OpenCV's 8-bit HSV conversion, with a lookup
table for each image as in ultralytics. The random draws depend on the seed and the
position of the sample. The other three images of a mosaic come from the same batch.

## Checked against the original loader { #checked-against-the-canonical-loader }

`python zoo/detection_yolo/check.py YOLO_DIR` uses the COCO val2017 images with LVIS
boxes. It replays Forebay's random draws through the ultralytics classes and compares the
results.

| | result |
|---|---|
| mosaic + perspective + RandomHSV + RandomFlip vs ultralytics replayed with Forebay's draws | 0.0006 levels mean |
| kept boxes per image / boxes and classes | identical |
| centre / scale / translation draws | U[320, 960) / U(0.5, 1.5) / 640 x U(0.4, 0.6) |

## Throughput

The workload is LVIS val2017 at an image size of 640, in batches of 16.
See [Performance](../performance/index.md#method) for the timing and memory measurements.

To reproduce the workload, run `python zoo/detection_yolo/bench.py YOLO_DIR`.

<!-- zoo:rates -->

=== "A100"

    A100 40 GB with 16 CPU cores. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (21 workers) | 1,442/s | 0.73× | 4.98 GiB | 0.04 GiB | 1.12 s |
    | Optimised PyTorch (21 workers) | 1,977/s | 1.00× | 4.42 GiB | 0.04 GiB | 1.06 s |
    | Forebay default | 4,784/s | 2.42× | 0.11 GiB | 0.00 GiB | 0.15 s |
    | Forebay primed | 4,794/s | 2.42× | 0.20 GiB | 0.16 GiB | 0.12 s |

=== "Local Ryzen"

    Ryzen 5 3600 with an RTX 2060 SUPER. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (8 workers) | 485/s | 0.88× | 2.13 GiB | 0.04 GiB | 1.41 s |
    | Optimised PyTorch (4 workers) | 553/s | 1.00× | 0.45 GiB | 0.04 GiB | 0.75 s |
    | Forebay default | 4,205/s | 7.60× | 0.14 GiB | 0.00 GiB | 0.14 s |
    | Forebay primed | 3,850/s | 6.96× | 0.36 GiB | 0.13 GiB | 0.28 s |

<!-- /zoo:rates -->

## Caveats

- CopyPaste and MixUp are not implemented. Both are off by default in ultralytics.
- Forebay takes the other images of a mosaic from the current batch. ultralytics takes
  them from a buffer of images it loaded recently.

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
