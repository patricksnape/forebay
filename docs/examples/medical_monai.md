# Medical 3D patches: MONAI RandCropByPosNegLabeld (MSD Spleen)

## What the canonical loader does
MONAI 1.6 (its own functions in `reference.py`): `map_binary_to_indices` (foreground = label > 0; background = label 0 and image > `image_threshold`) and `generate_pos_neg_label_crop_centers` (class chosen by `pos / (pos + neg)`, a uniform voxel of it, centre corrected so the crop fits). Configured as the spleen tutorial does: `ScaleIntensityRanged(-57, 164, 0, 1, clip)`, then `RandCropByPosNegLabeld(96^3, pos=1, neg=1, num_samples=4, image_key="image", image_threshold=0)`.

## The forebay pipeline
Data: `python zoo/medical_monai/prepare.py Task09_Spleen OUT` ingests 8 cases with `image_threshold=-57` (stored HU, so "> 0 after the tutorial's scaling") and without. `ingest_volumes(image_threshold=)` stores the valid background as runs of the linear voxel index (854 KB per 512x512x51 volume), which the patch sampler draws from uniformly.

```python
--8<-- "zoo/medical_monai/forebay_loader.py"
```

[`Pipeline.patches`][forebay.Pipeline.patches] cuts `samples` patches of `size` from each volume in a batch item, drawing a class by `pos` / `neg` weights and applying the intensity window `(-57, 164, 0, 1)` (clipped) on the GPU.

## Checked against the canonical loader
`python zoo/medical_monai/check.py Task09_Spleen OUT`.

| | MONAI | forebay |
|---|---|---|
| drawn centres on foreground | 0.5 (pos ratio) | 0.504 |
| background drawn centres in air | 0 | 0 (with image_threshold) |
| corrected centres on foreground | 0.109 | 0.106 |
| corrected background centres in air | 0.370 | 0.380 (0.585 without image_threshold) |
| centre position per axis (TV) | | <= 0.042 |
| patch voxels vs scaled raw crop | | max 6e-8 |

## Throughput
MSD Spleen, 4 patches of 96^3 per volume, batch 8. Measured on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads), data in the page cache, samples/s in steady state (median of alternating runs). "As-is" is forebay on the data as it is (indexed in place, default settings); "baked + tuned" is forebay on data prepared with [`bake_for`][forebay.bake_for] and settings from [`tune`][forebay.tune]. Method: [Performance](../performance/index.md).

| canonical (MONAI CacheDataset, 4 workers) | as-is (ingested volumes) | baked + tuned |
|---|---|---|
| 33/s | 1,227/s (x37) | 1,174/s (window plan) |

The plain path is GPU-bound (nvCOMP decompress + patch gather); on page-cached volumes it is faster than the window plan.

## Caveats
- forebay cuts patches from volumes as ingested. MONAI pipelines usually resample first (`Spacingd`, `Orientationd`); do that at ingest (`preprocess=`).
- Axes shorter than the patch: MONAI's `allow_smaller` shrinks the crop, forebay pads it (`pad_value`).
