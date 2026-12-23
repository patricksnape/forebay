# Detection, LVIS: detectron2 repeat-factor sampling + aspect-ratio grouping

Canonical (detectron2, ported in reference.py because it needs a compiled install):
- `RepeatFactorTrainingSampler.repeat_factors_from_category_frequency`: r(c) = max(1, sqrt(t / f(c))),
  f(c) the share of images with category c; an image's r = max over its categories; t = 0.001.
- `_get_epoch_indices`: stochastic rounding per epoch (floor(r) + (U < frac)); an epoch holds sum(r).
- `AspectRatioGroupedDataset`: batches of one orientation (w > h or not).
- Mapper (not compared, see gaps): ResizeShortestEdge(short side from 640..800, max 1333), flip,
  `ImageList.from_tensors(size_divisibility=32)` pads each batch to its largest image.
Sources: detectron2 data/samplers/distributed_sampler.py, data/common.py, data/dataset_mapper.py.

Data: `python zoo/detection_lvis/prepare.py COCO_VAL2017 LVIS_V1_VAL_JSON OUT` (the val2017 part of
LVIS v1 val, 4,752 annotated images; categories as an annotation set `lvis` with Tags).
forebay: `Plan(weights=RepeatFactor("cats"), rule=Homogeneous("orient"), window=StorageWindow(...))`.

Check (`python zoo/detection_lvis/check.py OUT`, 4 epochs, batch 16):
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

Gaps found:
- FIXED: RepeatFactor redistributed uses over an epoch of N (rare images traded against common
  ones); it is now absolute like Mixture(repeat=): an epoch holds sum(r), as in detectron2.
- FIXED: PlanView.epoch_samples reported the row count for weighted / window plans (also used by
  tradeoffs' $/epoch); now the epoch's steps x batch.
- FIXED (gap G): `forebay.Pipeline(plan, forebay.Image()).transform(forebay.ResizeShortestEdge((640, ..., 800), max_size=1333,
  divisibility=32), forebay.HFlip())`: per image a drawn short side (detectron2 get_output_shape rounding),
  placed top-left on a per-batch canvas (the batch's largest, rounded up to 32; computed from the
  manifest sizes before reading, so the engine allocates the batch exactly), zeros elsewhere, flip
  keeps the image top-left; batch["image_size"] each (h, w). Window plans compute the canvas per
  batch; other plans use the largest canvas.
- FIXED: instance masks: image batches report each item's source rectangle and flip (batch["crop"],
  batch["flip"]); `Instances` moves boxes and polygon masks with the image (crop_boxes / crop_points):
  == detectron2's resize / flip arithmetic to 6e-5 px (1,353 polygons). Polygons as detectron2's
  PolygonMasks; rasterising them is the model's.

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
