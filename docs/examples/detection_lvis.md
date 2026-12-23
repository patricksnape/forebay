# Detection: LVIS with detectron2 repeat-factor sampling and aspect grouping

## What the canonical loader does
`reference.py` ports detectron2, which needs a compiled install. The sources are `data/samplers/distributed_sampler.py`, `data/common.py` and `data/dataset_mapper.py`.

- `RepeatFactorTrainingSampler.repeat_factors_from_category_frequency` gives each category `c` the repeat factor `r(c) = max(1, sqrt(t / f(c)))`, where `f(c)` is the share of images that contain `c` and `t = 0.001`. An image's `r` is the maximum over its categories.
- `_get_epoch_indices` rounds each repeat factor stochastically per epoch (`floor(r) + (U < frac)`), so an epoch holds `sum(r)` samples.
- `AspectRatioGroupedDataset` gives each batch one orientation: either `w > h` or not.
- The mapper applies `ResizeShortestEdge`, with the short side drawn from 640..800 and the long side at most 1333, then a flip. `ImageList.from_tensors(size_divisibility=32)` pads each batch to its largest image.

## The forebay pipeline
`python zoo/detection_lvis/prepare.py COCO_VAL2017 LVIS_V1_VAL_JSON OUT` prepares the data: the val2017 part of LVIS v1 val, 4,752 annotated images. The categories become an annotation set `lvis` of [`Tags`][forebay.annotations.Tags].

```python
--8<-- "zoo/detection_lvis/forebay_loader.py"
```

- [`forebay.RepeatFactor`][forebay.RepeatFactor] gives detectron2's repeat factors, and an epoch holds `sum(r)` uses.
- [`forebay.Homogeneous`][forebay.Homogeneous] keeps one orientation per batch. It needs a [`forebay.StorageWindow`][forebay.StorageWindow] plan.
- In `train_pipeline`, [`forebay.Image`][forebay.Image] with `ResizeShortestEdge` resizes the short side to a drawn length and caps the long side. Each image sits at the top left of a per-batch canvas, with zeros elsewhere. The canvas is the batch's largest image rounded up to 32, computed from the manifest sizes before any image is read. `batch["image_size"]` holds each image's `(h, w)`.
- In `instances_pipeline`, image batches report each item's source rectangle in `batch["crop"]` and its flip in `batch["flip"]`. The `Instances` map stage moves boxes and polygons with `forebay.geometric.crop_boxes` and `crop_points`, and finds each image's annotations through [`forebay.source_rows`][forebay.source_rows].

## Checked against the canonical loader
`python zoo/detection_lvis/check.py OUT` runs the check over 4 epochs at batch 16.

| | detectron2 | forebay |
|---|---|---|
| repeat factors | mean 1.078 | identical (max diff 0) |
| mean uses per image per epoch | 1.078 | 1.081 |
| corr(uses, r) over 4 epochs | 0.948 | 0.933 |
| samples with a rare / common / only-frequent category | 3.3 / 18.8 / 77.9% | 3.3 / 18.7 / 78.0% |
| category distribution (TV) | | 0.011 |
| one orientation per batch | 100% | 99.9% |
| image sizes == ResizeShortestEdge(640..800, 1333) output shapes | | 656 / 656 |
| short side uniform over the 6 choices | | yes |
| batch canvas == largest image rounded up to 32; zero padding, images top-left | | yes |
| pixels vs PIL bilinear (detectron2 ResizeTransform) of the (flipped) image | | 0.16 levels mean; flipped 48% |
| box / polygon transform vs detectron2 | | equal to 6e-5 px (1,353 polygons) |

## Throughput
The workload is repeat-factor sampling with aspect grouping at batch 16. Figures are samples/s in steady state, the median of alternating runs, on an A100-SXM4-40GB with 16 CPU cores and 64 GiB of RAM (Modal) and the data in the page cache. "As-is" is forebay on the data as it is, indexed in place with default settings. "Primed + tuned" is forebay on data prepared with [`prime_for`][forebay.priming.prime_for], with settings from [`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

| loader | rate | vs canonical | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| detectron2 mapper (workers 12) | 851/s |  | 1.9 GB | 0.1 GB | 0.97 s |
| forebay as-is (JPEGs in place) | 7,532/s | x8.9 | 1.0 GB | 0.8 GB | 0.38 s |
| forebay primed + tuned | 9,740/s | x11.4 | 1.0 GB | 0.8 GB | 0.40 s |

The cores set the pace: decoding the JPEGs at full size keeps all 16 busy, while the GPU is at 56% as-is and 75% primed. COCO's images are mostly smaller than the 800-pixel short side, so priming stores them at about their size, and it gains less here (+29%) than in entries whose training resolution is smaller than their images.

## Caveats
- Polygons move with the image but are not rasterised. Masks are the model's job.
- The pixel comparison is against PIL bilinear on the decoded image. forebay decodes at a reduced DCT scale and resizes on the GPU.

## Upstream
[facebookresearch/detectron2](https://github.com/facebookresearch/detectron2/tree/8b61e102e7708427e039ecd9691bf159f4d34e5d) at commit `8b61e102e7708427e039ecd9691bf159f4d34e5d` (commit of 2026-12-18, the current head; the last release, v0.6, is from 2021).

- The "upstream default" row runs a port: detectron2 needs a compiled install.
- Upstream's own machine settings: 4 workers, batches of 16 images. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| repeat-factor sampling | [`detectron2/data/samplers/distributed_sampler.py`, line 130](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/data/samplers/distributed_sampler.py#L130-L251) |
| dataset mapper | [`detectron2/data/dataset_mapper.py`, line 144](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/data/dataset_mapper.py#L144-L186) |
| image reading | [`detectron2/data/detection_utils.py`, line 166](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/data/detection_utils.py#L166-L186) |
| resize (Pillow) | [`detectron2/data/transforms/transform.py`, line 94](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/data/transforms/transform.py#L94-L147) |
| batches by aspect ratio | [`detectron2/data/common.py`, line 302](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/data/common.py#L302-L339) |
| padding, on the GPU | [`detectron2/modeling/meta_arch/rcnn.py`, line 223](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/modeling/meta_arch/rcnn.py#L223-L234) |
| `DataLoader` | [`detectron2/data/build.py`, line 294](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/data/build.py#L294-L389) |
| workers | [`detectron2/config/defaults.py`, line 115](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/config/defaults.py#L115-L119) |

Where our loader differs from upstream's:

- images only: the boxes and masks are not collated, in any row
- the sampler's epochs come from `reference.py`, which ports its repeat factors and aspect-ratio groups
- pinned batches
