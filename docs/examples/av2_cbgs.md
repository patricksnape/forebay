# Driving: class-balanced grouping and sampling (mmdet3d CBGS) on Argoverse 2

Argoverse 2 stands in for nuScenes: it is public and needs no account.

## What the canonical loader does
mmdet3d `CBGSDataset._get_sample_indices` (ported in `reference.py`): for each class, the samples containing it (`D` in total); every class draws `int(D / C)` samples with replacement from its own, so a sample counts once per class it holds.

## The forebay pipeline
Data: 4 Argoverse 2 Sensor val logs; `prepare.py` writes one row per annotated lidar sweep (628) with the 7 ring cameras' nearest frames, indexed in place, and the 14 categories as an annotation [`Tags`][forebay.Tags] set.

```python
--8<-- "zoo/av2_cbgs/forebay_loader.py"
```

- [`forebay.Balance("cats", multi=forebay.Multi.SUM)`][forebay.Balance]: per-class shares summed over a sample's classes (CBGS); untagged samples get weight 0. `epoch_size` is `C x int(D / C)`.
- One [`Pipeline.image`][forebay.Pipeline.image] lane per camera (`crop=forebay.Crop.NONE`, 256 x 512).
- [`Pipeline.offsets`][forebay.Pipeline.offsets] gathers the previous 5 sweeps' row ids within the log (`groups=log`) as `batch["sweeps"]`, with `*_is_pad` at a log start.

## Checked against the canonical loader
`python zoo/av2_cbgs/check.py DATA` (40 forebay epochs vs 40 CBGS draws).

| | CBGS | forebay |
|---|---|---|
| epoch length | 3,332 | 3,332 |
| uses per sample vs expected (mean abs) | 0.294 (its draws) | 0.068 |
| correlation of uses | | 0.989 |
| class occurrence in the sampled set (TV) | | 0.0008 (rarest 0.6% -> 1.4%) |
| 7 cameras vs the files at the row | | 0.85 uint8 levels |
| previous sweeps within the log | | yes |

## Throughput
AV2 val, 7 ring cameras at 256 x 512, CBGS, batch 4. Measured on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads), data in the page cache, samples/s in steady state (median of alternating runs). "As-is" is forebay on the data as it is (indexed in place, default settings); "baked + tuned" is forebay on data prepared with [`bake_for`][forebay.bake_for] and settings from [`tune`][forebay.tune]. Method: [Performance](../performance/index.md).

| canonical (mmdet3d path ported: CBGS + cv2 multi-view load, 12 workers) | as-is | baked + tuned |
|---|---|---|
| 38/s | 241/s (x6.4; 7 image lanes, 2 decode threads each) | not measured |

CPU-bound on the seven large camera JPEGs per sample (about 7.4 ms each).

## Caveats
- Lidar sweep point clouds are not read or ego-motion compensated (`LoadPointsFromMultiSweeps`); forebay gathers the sweep rows and loading them would be a custom map stage. At a log start mmdet3d uses fewer sweeps, forebay repeats the first with `*_is_pad`.
- CBGS draws its list once for all epochs; forebay draws per epoch (same expectation).
- Camera intrinsics and extrinsics under geometric augmentation are not covered.
