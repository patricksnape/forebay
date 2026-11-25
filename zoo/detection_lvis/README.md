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
forebay: `Plan(weights=RepeatFactor("cats"), rule=Homogeneous("orient"), window=Window(...))`.

Check (`python zoo/detection_lvis/check.py OUT`, 4 epochs, batch 16):
| | detectron2 | forebay |
|---|---|---|
| repeat factors | mean 1.078 | identical (max diff 0) |
| mean uses per image per epoch | 1.078 | 1.081 |
| corr(uses, r) over 4 epochs | 0.948 | 0.933 |
| samples with a rare / common / only-frequent category | 3.3 / 18.8 / 77.9% | 3.3 / 18.7 / 78.0% |
| category distribution (TV) | | 0.011 |
| one orientation per batch | 100% | 99.9% |

Gaps found:
- FIXED: RepeatFactor redistributed uses over an epoch of N (rare images traded against common
  ones); it is now absolute like Mixture(repeat=): an epoch holds sum(r), as in detectron2.
- FIXED: PlanView.epoch_samples reported the row count for weighted / window plans (also used by
  tradeoffs' $/epoch); now the epoch's steps x batch.
- OPEN (gap G): ResizeShortestEdge with a random short side and max size, then padding each batch to
  its largest image (size divisibility 32). forebay emits one fixed output size per lane.
- OPEN: instance masks (polygons -> bitmasks) through the geometric transform.
