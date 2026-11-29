# Detection: LVIS with detectron2 repeat-factor sampling and aspect grouping

## What the canonical loader does
detectron2 (ported in `reference.py`, as it needs a compiled install). Sources: `data/samplers/distributed_sampler.py`, `data/common.py`, `data/dataset_mapper.py`.

- `RepeatFactorTrainingSampler.repeat_factors_from_category_frequency`: `r(c) = max(1, sqrt(t / f(c)))`, `f(c)` the share of images containing category `c`; an image's `r` is the maximum over its categories; `t = 0.001`.
- `_get_epoch_indices`: stochastic rounding per epoch (`floor(r) + (U < frac)`); an epoch holds `sum(r)` samples.
- `AspectRatioGroupedDataset`: each batch has one orientation (`w > h` or not).
- Mapper: `ResizeShortestEdge` (short side from 640..800, long side at most 1333), flip, and `ImageList.from_tensors(size_divisibility=32)`, which pads each batch to its largest image.

## The forebay pipeline
Data: `python zoo/detection_lvis/prepare.py COCO_VAL2017 LVIS_V1_VAL_JSON OUT` (the val2017 part of LVIS v1 val, 4,752 annotated images; categories as an annotation set `lvis` of [`Tags`][forebay.Tags]).

```python
--8<-- "zoo/detection_lvis/forebay_loader.py"
```

- [`forebay.RepeatFactor("cats", thresh=...)`][forebay.RepeatFactor] gives detectron2's repeat factors; an epoch holds `sum(r)` uses.
- [`forebay.Homogeneous("orient")`][forebay.Homogeneous] keeps one orientation per batch; it needs a [`forebay.Window`][forebay.Window] plan.
- `train_pipeline`: [`Pipeline.image`][forebay.Pipeline.image] with `crop=forebay.Crop.SHORT_EDGE`, a drawn short side, `max_size` and `size_divisibility=32`. Each image is placed top-left on a per-batch canvas (the batch's largest image, rounded up to 32, computed from the manifest sizes before reading), zeros elsewhere; `batch["image_size"]` holds each image's `(h, w)`.
- `instances_pipeline`: image batches report each item's source rectangle and flip (`batch["crop"]`, `batch["flip"]`); the `Instances` map stage moves boxes and polygons with `forebay.geometric.crop_boxes` / `crop_points` using [`forebay.source_rows`][forebay.source_rows] to find each image's annotations.

## Checked against the canonical loader
`python zoo/detection_lvis/check.py OUT`, 4 epochs, batch 16.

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
Repeat-factor sampling + aspect grouping, batch 16. Measured on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads), data in the page cache, samples/s in steady state (median of alternating runs). "As-is" is forebay on the data as it is (indexed in place, default settings); "baked + tuned" is forebay on data prepared with [`bake_for`][forebay.bake_for] and settings from [`tune`][forebay.tune]. Method: [Performance](../performance/index.md).

| canonical (detectron2 mapper, 12 workers) | as-is | baked + tuned |
|---|---|---|
| 331/s | 2,791/s (x8.4) | 3,862/s (x11.7; JPEG baked at 800 / 1333) |

CPU-bound at the physical cores (JPEG decode at 800 x 1333).

## Caveats
- Polygons are moved with the image but not rasterised; masks are the model's job.
- The pixel comparison is against PIL bilinear on the decoded image; forebay decodes at a reduced DCT scale and resizes on the GPU.
