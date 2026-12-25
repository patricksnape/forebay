# Detection, LVIS: detectron2 repeat-factor sampling + aspect-ratio grouping

## Original loader

detectron2, ported in `reference.py` because it needs a compiled install.

- `RepeatFactorTrainingSampler.repeat_factors_from_category_frequency`: r(c) = max(1, sqrt(t / f(c))),
  f(c) the share of images with category c; an image's r = max over its categories; t = 0.001.
- `_get_epoch_indices`: stochastic rounding per epoch (floor(r) + (U < frac)); an epoch holds sum(r).
- `AspectRatioGroupedDataset`: batches of one orientation (w > h or not).
- Mapper: ResizeShortestEdge(short side from 640..800, max 1333), flip,
  `ImageList.from_tensors(size_divisibility=32)` pads each batch to its largest image.

Sources: detectron2 data/samplers/distributed_sampler.py, data/common.py, data/dataset_mapper.py.

## Forebay pipeline

`Plan(weights=RepeatFactor("cats"), batching=Homogeneous("orient"), shuffle=StorageWindow(...))`.

## Data

`python zoo/detection_lvis/prepare.py COCO_VAL2017 LVIS_V1_VAL_JSON OUT` (the val2017 part of
LVIS v1 val, 4,752 annotated images; categories as an annotation set `lvis` with Tags).

## Check

`python zoo/detection_lvis/check.py OUT`, 4 epochs, batch 16:

| | detectron2 | Forebay |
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

## Throughput

`python zoo/detection_lvis/bench.py LVIS_INDEX` compares the loaders.
[Performance](../../docs/performance/index.md) has the results.

## Differences

- An epoch holds sum(r) samples, as in detectron2.
- 99.9% of Forebay's batches hold one orientation, against 100%.
- Window plans compute the canvas per batch; other plans use the largest canvas. `batch["image_size"]` holds each
  image's (h, w) on it.
- `Instances` moves boxes and polygon masks with the image, from each item's source rectangle and flip
  (`batch["crop"]`, `batch["flip"]`): equal to detectron2's arithmetic to 6e-5 px over 1,353 polygons. The polygons are
  detectron2's PolygonMasks; rasterising them is left to the model.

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
