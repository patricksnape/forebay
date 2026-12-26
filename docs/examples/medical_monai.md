# Sample 3D medical image patches { #medical-3d-patches-monai-randcropbyposneglabeld-msd-spleen }

A CT scan is often too large to train on whole, and the organ you care about may fill a
small part of it. A common answer is to cut small patches, half of them centred on the
organ. This example does this for the spleen, on the Medical Segmentation Decathlon, with
the sampling rule of MONAI's `RandCropByPosNegLabeld`.

## What the original loader does { #what-the-canonical-loader-does }

`reference.py` calls the functions of MONAI 1.6.

1. `map_binary_to_indices` sorts the voxels into two lists. *Foreground* voxels have a
   label above 0. *Background* voxels have the label 0 and an image value above
   `image_threshold`, which leaves out the air around the patient.
2. `generate_pos_neg_label_crop_centers` picks the foreground with probability
   `pos / (pos + neg)` and draws one voxel of the chosen list as the centre.
3. It moves the centre if the crop would not fit in the volume.

The settings follow MONAI's spleen tutorial. `ScaleIntensityRanged(-57, 164, 0, 1, clip)`
scales the image, and
`RandCropByPosNegLabeld(96^3, pos=1, neg=1, num_samples=4, image_key="image", image_threshold=0)`
cuts four crops from each volume.

## The Forebay pipeline

First write the volumes as a Forebay dataset.

```sh
python zoo/medical_monai/prepare.py Task09_Spleen OUT
```

The script calls [`forebay.ingest.volumes`][forebay.ingest.volumes] on 8 cases, once with
`image_threshold=-57` and once without. The stored volumes are in Hounsfield units, so -57
is the same as MONAI's threshold of 0 after scaling.

Finding valid background voxels takes a scan of the whole volume, so it happens here and
not in training. Forebay stores them as runs of consecutive voxels. A volume of 512 x 512
x 51 needs 854 KB for its list, and training draws from it uniformly.

```python
--8<-- "zoo/medical_monai/forebay_loader.py"
```

[`forebay.Patches`][forebay.Patches] takes four patches of 96 x 96 x 96 voxels from each volume.
[`Foreground("label", fraction=0.5)`][forebay.Foreground] centres half of them on the
foreground, like MONAI's `pos=1, neg=1`.

Two [`forebay.Tensor`][forebay.Tensor] sources read the image and its label map, and the
same patch cuts both. `intensity=(-57, 164, 0, 1)` scales and clips the image on the GPU.

## Checked against the original loader { #checked-against-the-canonical-loader }

`python zoo/medical_monai/check.py Task09_Spleen OUT` runs the check.

| | MONAI | Forebay |
|---|---|---|
| drawn centres on foreground | 0.5 (pos ratio) | 0.504 |
| background drawn centres in air | 0 | 0 (with image_threshold) |
| corrected centres on foreground | 0.109 | 0.106 |
| corrected background centres in air | 0.370 | 0.380 (0.585 without image_threshold) |
| centre position per axis (TV) | | <= 0.042 |
| patch voxels vs scaled raw crop | | max 6e-8 |

A *drawn* centre is the voxel that was picked. A *corrected* centre is where it ends up
after moving the patch inside the volume, which can be in air or off the organ. TV is the
total variation distance between two distributions, and is 0 when they are identical.

## Throughput

The workload is the spleen task with 4 patches of 96 x 96 x 96 per volume, in batches of 8.
See [Performance](../performance/index.md#method) for the timing and memory measurements.

<!-- zoo:rates -->

=== "A100"

    A100 40 GB with 16 CPU cores. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (5 workers) | 61.45/s | 0.05× | 3.49 GiB | 0.11 GiB | 2.58 s |
    | Optimised PyTorch (0 workers) | 1,298/s | 1.00× | 0.76 GiB | 1.43 GiB | 1.89 s |
    | Forebay default | 2,055/s | 1.58× | 1.57 GiB | 0.69 GiB | 0.37 s |
    | Forebay tuned | 18,709/s | 14.41× | 2.17 GiB | 1.34 GiB | 0.47 s |
    | Forebay default + window plan | 2,010/s | — | 2.80 GiB | 0.72 GiB | 0.59 s |

=== "Local Ryzen"

    Ryzen 5 3600 with an RTX 2060 SUPER. Each repeat ran for at least 20 s.

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (8 workers) | 36.44/s | 0.02× | 2.93 GiB | 0.11 GiB | 6.20 s |
    | Optimised PyTorch (0 workers) | 2,017/s | 1.00× | 0.80 GiB | 1.41 GiB | 6.64 s |
    | Forebay default | 3,064/s | 1.52× | 1.59 GiB | 0.91 GiB | 1.19 s |
    | Forebay tuned | 8,617/s | 4.27× | 1.56 GiB | 1.25 GiB | 1.19 s |
    | Forebay default + window plan | 1,465/s | — | 2.76 GiB | 0.88 GiB | 1.99 s |

<!-- /zoo:rates -->

The optimised PyTorch loader keeps the volumes on the GPU. The local Forebay run caches
256 MiB of decompressed chunks by default. Tuning selected 1 GiB. The A100 run used no default cache.

## Caveats

- **Resample before you train.** MONAI pipelines usually run `Spacingd` and `Orientationd`
  first. Forebay cuts patches from the volumes as you stored them. Pass a `preprocess`
  function to `forebay.ingest.volumes` to do this once.
- **Short axes are padded.** If an axis is shorter than the box, Forebay fills the rest
  with a pad value. MONAI's `allow_smaller` returns a smaller crop.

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
