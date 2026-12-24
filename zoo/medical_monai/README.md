# Medical 3D patches: MONAI RandCropByPosNegLabeld (MSD Spleen tutorial)

## Original loader

MONAI 1.6, its own functions in `reference.py`: `map_binary_to_indices` (fg = label > 0;
bg = label 0 and image > image_threshold) and `generate_pos_neg_label_crop_centers` (class by
pos / (pos + neg), a uniform voxel of it, centre corrected so the crop fits), as the spleen tutorial
sets it: ScaleIntensityRanged(-57, 164, 0, 1, clip), RandCropByPosNegLabeld(96^3, pos 1, neg 1,
num_samples 4, image_key image, image_threshold 0).

## Forebay pipeline

`forebay.Plan(units=forebay.Boxes(size=(96,)*3, per_row=4, center=forebay.Foreground("label",
fraction=0.5)))` with `forebay.Tensor("image", role=forebay.Role.IMAGE, intensity=(-57, 164, 0, 1))` and
`forebay.Tensor("label", role=forebay.Role.MASK, belongs_to="image")`.

## Data

`python zoo/medical_monai/prepare.py Task09_Spleen OUT`: 8 cases, ingested with
`image_threshold=-57` (stored HU, i.e. > 0 after the tutorial's scaling) and without.

## Check

`python zoo/medical_monai/check.py Task09_Spleen OUT`:

| | MONAI | Forebay |
|---|---|---|
| drawn centres on foreground | 0.5 (pos ratio) | 0.504 |
| background drawn centres in air | 0 | 0 (with image_threshold) |
| corrected centres on foreground | 0.109 | 0.106 |
| corrected background centres in air | 0.370 | 0.380 (0.585 without image_threshold) |
| centre position per axis (TV) | | <= 0.042 |
| patch voxels vs scaled raw crop | | max 6e-8 |

## Throughput

`python zoo/medical_monai/bench.py TASK09_SPLEEN VOLUMES_DIR` compares the loaders.
[Performance](../../docs/performance/index.md) has the results.

## Differences

- MONAI pipelines usually resample first (Spacingd, Orientationd). Forebay cuts from the volumes as ingested; resample at
  ingest with `preprocess=`.
- On an axis shorter than the patch, MONAI's `allow_smaller` shrinks the crop and Forebay pads it (`pad_value`).
- `forebay.ingest.volumes(image_threshold=)` stores the valid background as runs of the linear voxel index, 854 KB per
  512 x 512 x 51 volume (53 MB as a voxel list). The sampler draws uniformly over them.

## Upstream
[Project-MONAI/tutorials](https://github.com/Project-MONAI/tutorials/tree/6479351b47857b95d120a6ab6f204f27b095ccf5) at commit `6479351b47857b95d120a6ab6f204f27b095ccf5` (commit of 2026-12-18, the current head; no releases. MONAI itself is the installed 1.6.2).

- The "upstream default" row runs MONAI's transforms, `CacheDataset` and `DataLoader`, imported, in the tutorial's order.
- Upstream's own machine settings: 4 workers, batches of 2 volumes with 4 patches each. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| transforms | [`3d_segmentation/spleen_segmentation_3d.ipynb`, line 275](https://github.com/Project-MONAI/tutorials/blob/6479351b47857b95d120a6ab6f204f27b095ccf5/3d_segmentation/spleen_segmentation_3d.ipynb?plain=1#L275-L308) |
| cache and `DataLoader` | [`3d_segmentation/spleen_segmentation_3d.ipynb`, line 409](https://github.com/Project-MONAI/tutorials/blob/6479351b47857b95d120a6ab6f204f27b095ccf5/3d_segmentation/spleen_segmentation_3d.ipynb?plain=1#L409-L414) |
| the fast recipe's transforms (optimized torch) | [`acceleration/fast_training_tutorial.ipynb`, line 290](https://github.com/Project-MONAI/tutorials/blob/6479351b47857b95d120a6ab6f204f27b095ccf5/acceleration/fast_training_tutorial.ipynb?plain=1#L290-L377) |
| the fast recipe's loader (optimized torch) | [`acceleration/fast_training_tutorial.ipynb`, line 421](https://github.com/Project-MONAI/tutorials/blob/6479351b47857b95d120a6ab6f204f27b095ccf5/acceleration/fast_training_tutorial.ipynb?plain=1#L421-L431) |
| crop centres | [`monai/transforms/utils.py`, line 641](https://github.com/Project-MONAI/MONAI/blob/a85d75e11cdd9c6d6d13500dc7f3960dd07dd7d3/monai/transforms/utils.py#L641-L696) |
| foreground and background voxels | [`monai/transforms/utils.py`, line 447](https://github.com/Project-MONAI/MONAI/blob/a85d75e11cdd9c6d6d13500dc7f3960dd07dd7d3/monai/transforms/utils.py#L447-L480) |

Where our loader differs from upstream's:

- no resampling, orientation or foreground crop: Forebay's volumes were written without them
- the workers persist: an epoch here is 4 batches, and restarting them would dominate
- the case 95 slices deep is zero-padded to 96, so that batches collate
