# Medical 3D patches: MONAI RandCropByPosNegLabeld (MSD Spleen)

## What the canonical loader does
`reference.py` uses MONAI 1.6's own functions. `map_binary_to_indices` splits the voxels into foreground (label > 0) and background (label 0 and image > `image_threshold`). `generate_pos_neg_label_crop_centers` chooses a class with probability `pos / (pos + neg)`, picks a uniform voxel of that class, and corrects the centre so the crop fits. The configuration follows the spleen tutorial: `ScaleIntensityRanged(-57, 164, 0, 1, clip)`, then `RandCropByPosNegLabeld(96^3, pos=1, neg=1, num_samples=4, image_key="image", image_threshold=0)`.

## The forebay pipeline
`python zoo/medical_monai/prepare.py Task09_Spleen OUT` ingests 8 cases both with an image threshold of -57 and without one. The volumes store HU, so -57 means "> 0 after the tutorial's scaling". At ingest, `ingest_volumes` stores the valid background as runs of the linear voxel index, 854 KB per 512x512x51 volume, and the patch sampler draws from these runs uniformly.

```python
--8<-- "zoo/medical_monai/forebay_loader.py"
```

[`Pipeline.patches`][forebay.Pipeline.patches] cuts a number of fixed-size patches from each volume in a batch item. It draws a class by the positive and negative weights. It applies the intensity window `(-57, 164, 0, 1)`, clipped, on the GPU.

## Checked against the canonical loader
`python zoo/medical_monai/check.py Task09_Spleen OUT` runs the check.

| | MONAI | forebay |
|---|---|---|
| drawn centres on foreground | 0.5 (pos ratio) | 0.504 |
| background drawn centres in air | 0 | 0 (with image_threshold) |
| corrected centres on foreground | 0.109 | 0.106 |
| corrected background centres in air | 0.370 | 0.380 (0.585 without image_threshold) |
| centre position per axis (TV) | | <= 0.042 |
| patch voxels vs scaled raw crop | | max 6e-8 |

## Throughput
The workload is MSD Spleen with 4 patches of 96^3 per volume, at batch 8. Figures are samples/s in steady state, the median of alternating runs, on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads) and the data in the page cache. "As-is" is forebay on the data as it is, indexed in place with default settings. "Primed + tuned" is forebay on data prepared with [`prime_for`][forebay.prime_for], with settings from [`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

| canonical (MONAI CacheDataset, 4 workers) | as-is (ingested volumes) | primed + tuned |
|---|---|---|
| 33/s | 1,227/s (x37) | 1,174/s (window plan) |

The plain path is GPU-bound on nvCOMP decompression and the patch gather. On page-cached volumes it is faster than the window plan.

## Caveats
- forebay cuts patches from the volumes as they were ingested. MONAI pipelines usually resample first with `Spacingd` and `Orientationd`. With forebay, do that at ingest with a `preprocess` function.
- When an axis is shorter than the patch, MONAI's `allow_smaller` shrinks the crop, while forebay pads it with a pad value.
