# Medical 3D patches: MONAI RandCropByPosNegLabeld (MSD Spleen tutorial)

Canonical (MONAI 1.6, its own functions in reference.py): `map_binary_to_indices` (fg = label > 0;
bg = label 0 and image > image_threshold) and `generate_pos_neg_label_crop_centers` (class by
pos / (pos + neg), a uniform voxel of it, centre corrected so the crop fits), as the spleen tutorial
sets it: ScaleIntensityRanged(-57, 164, 0, 1, clip), RandCropByPosNegLabeld(96^3, pos 1, neg 1,
num_samples 4, image_key image, image_threshold 0).

Data: `python zoo/medical_monai/prepare.py Task09_Spleen OUT`: 8 cases, ingested with
`image_threshold=-57` (stored HU, i.e. > 0 after the tutorial's scaling) and without.
forebay: `forebay.Plan(units=forebay.Boxes(size=(96,)*3, per_row=4, centre=forebay.Foreground("label",
fraction=0.5)))` with `forebay.Tensor("image", role=forebay.Role.IMAGE, intensity=(-57, 164, 0, 1))` and
`forebay.Tensor("label", role=forebay.Role.MASK, belongs_to="image")`.

Check (`python zoo/medical_monai/check.py Task09_Spleen OUT`):
| | MONAI | forebay |
|---|---|---|
| drawn centres on foreground | 0.5 (pos ratio) | 0.504 |
| background drawn centres in air | 0 | 0 (with image_threshold) |
| corrected centres on foreground | 0.109 | 0.106 |
| corrected background centres in air | 0.370 | 0.380 (0.585 without image_threshold) |
| centre position per axis (TV) | | <= 0.042 |
| patch voxels vs scaled raw crop | | max 6e-8 |

Gaps found:
- FIXED: background centres ignored the image (MONAI's image_key / image_threshold keeps crops out
  of air). `ingest_volumes(image_threshold=)` stores the valid background as runs of the linear
  voxel index in the FBVI index (854 KB per 512x512x51 volume, vs 53 MB as a voxel list); the
  patch sampler draws uniformly over them.
- OPEN: MONAI pipelines usually resample first (Spacingd, Orientationd); forebay cuts from volumes
  as ingested (resample at ingest with preprocess=). Axes shorter than the patch: MONAI
  allow_smaller shrinks the crop, forebay pads it (pad_value).
