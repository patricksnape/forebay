# Medical 3D patches: MONAI RandCropByPosNegLabeld (MSD Spleen)

## What the canonical loader does
`reference.py` uses MONAI 1.6's own functions. `map_binary_to_indices` splits the voxels into foreground (label > 0) and background (label 0 and image > `image_threshold`). `generate_pos_neg_label_crop_centers` chooses a class with probability `pos / (pos + neg)`, picks a uniform voxel of that class, and corrects the centre so the crop fits. The configuration follows the spleen tutorial: `ScaleIntensityRanged(-57, 164, 0, 1, clip)`, then `RandCropByPosNegLabeld(96^3, pos=1, neg=1, num_samples=4, image_key="image", image_threshold=0)`.

## The forebay pipeline
`python zoo/medical_monai/prepare.py Task09_Spleen OUT` ingests 8 cases both with an image threshold of -57 and without one. The volumes store HU, so -57 means "> 0 after the tutorial's scaling". At ingest, `ingest_volumes` stores the valid background as runs of the linear voxel index, 854 KB per 512x512x51 volume, and the patch sampler draws from these runs uniformly.

```python
--8<-- "zoo/medical_monai/forebay_loader.py"
```

`Plan(units=forebay.Boxes(size=(96, 96, 96), per_row=4, centre=forebay.Foreground("label", fraction=0.5)))` cuts four fixed-size boxes from each volume, half centred on foreground and half on background, as MONAI's `pos=1, neg=1`. [`forebay.Tensor`][forebay.Tensor] sources read the image and its label map, cut by the same box; the image's applies the intensity window `(-57, 164, 0, 1)`, clipped, on the GPU.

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
The workload is MSD Spleen with 4 patches of 96^3 per volume, at batch 8. Figures are samples/s in steady state, the median of alternating runs, on an A100-SXM4-80GB with 16 CPU cores and 64 GiB of RAM (Modal) and the data in the page cache. "As-is" is forebay on the data as it is, indexed in place with default settings. "Primed + tuned" is forebay on data prepared with [`prime_for`][forebay.priming.prime_for], with settings from [`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

| loader | rate | vs canonical | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| MONAI CacheDataset (workers 8) | 29/s |  | 3.2 GB | 0.1 GB | 2.70 s |
| forebay (ingested volumes) | 2,163/s | x74.3 | 1.9 GB | 0.8 GB | 0.70 s |
| forebay + window plan | 1,906/s | x65.5 | 3.1 GB | 0.8 GB | 1.46 s |

Both paths are GPU-bound (93-94% busy) on nvCOMP decompression and the patch gather. On page-cached volumes the plain path is faster than the window plan.

## Caveats
- forebay cuts patches from the volumes as they were ingested. MONAI pipelines usually resample first with `Spacingd` and `Orientationd`. With forebay, do that at ingest with a `preprocess` function.
- When an axis is shorter than the patch, MONAI's `allow_smaller` shrinks the crop, while forebay pads it with a pad value.
