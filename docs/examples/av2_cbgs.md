# Balance multi-camera driving data { #driving-class-balanced-grouping-and-sampling-mmdet3d-cbgs-on-argoverse-2 }

In driving data, cars appear in most frames and wheelchairs in very few. Class-balanced
grouping and sampling (CBGS), from mmdet3d, shows the rare classes more often. This
example reproduces it on Argoverse 2 and reads seven camera images for each sample.

CBGS is usually run on nuScenes. Argoverse 2 takes its place here because it is public and
needs no account.

## What the original loader does { #what-the-canonical-loader-does }

`reference.py` ports `CBGSDataset._get_sample_indices` from mmdet3d.

1. For each class, list the samples that contain it. Over all `C` classes, the lists hold
   `D` entries in total. A sample appears once for each class it holds.
2. From each list, draw `int(D / C)` samples with replacement.

Every class therefore contributes the same number of draws, however rare it is.

## The Forebay pipeline

The data is four logs from the Argoverse 2 Sensor validation set. `prepare.py` writes one
row per annotated lidar sweep, 628 in all. Each row names the nearest frame from each of
the seven ring cameras. The images are indexed in place. The 14 categories become an
annotation set of [`Tags`][forebay.annotations.Tags], since one sweep can hold several.

```python
--8<-- "zoo/av2_cbgs/forebay_loader.py"
```

Three parts of this loader do the work.

- **The weights.** [`forebay.Balance`][forebay.Balance] gives each class an equal share.
  With `multi=forebay.Multi.SUM`, a sample gets the sum of its classes' shares, which is
  the CBGS weighting. Samples without a tag get weight 0. The epoch has `C x int(D / C)`
  samples, as in CBGS.
- **The cameras.** Each camera has its own [`forebay.Image`][forebay.Image] source. It
  resizes the whole frame to 256 x 512 without cropping.
- **The previous sweeps.** [`forebay.Fields`][forebay.Fields] with
  [`forebay.RowOffsets`][forebay.RowOffsets] reads the timestamps of the previous five
  sweeps in the same log, followed by the sweep's own, into `batch["timestamp_ns"]`. At
  the start of a log some of those sweeps do not exist.
  `batch[forebay.keys.is_pad_of("timestamp_ns")]` marks them.

## Checked against the original loader { #checked-against-the-canonical-loader }

`python zoo/av2_cbgs/check.py DATA` compares 40 Forebay epochs with 40 CBGS draws.

| | CBGS | Forebay |
|---|---|---|
| epoch length | 3,332 | 3,332 |
| uses per sample vs expected (mean abs) | 0.294 (its draws) | 0.068 |
| correlation of uses | | 0.989 |
| class occurrence in the sampled set (TV) | | 0.0008 (rarest 0.6% -> 1.4%) |
| 7 cameras vs the files at the row | | 0.85 uint8 levels |
| previous sweeps within the log | | yes |

TV is the total variation distance between two distributions. It is 0 when they are
identical and 1 when they have nothing in common. The rarest class rises from 0.6% of the
data to 1.4% of the samples drawn.

## Throughput

The workload is the Argoverse 2 validation data with seven ring cameras at 256 x 512, CBGS sampling and batches of 4.
See [Performance](../performance/index.md#method) for the timing and memory measurements.

<!-- zoo:rates -->

=== "A100"

    A100 40 GB with 16 CPU cores. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (16 workers) | 164/s | 0.56× | 1.77 GiB | 0.04 GiB | 1.19 s |
    | Optimised PyTorch (16 workers) | 294/s | 1.00× | 1.58 GiB | 0.04 GiB | 1.05 s |
    | Forebay default | 365/s | 1.24× | 0.90 GiB | 0.16 GiB | 0.29 s |
    | Forebay primed | 2,290/s | 7.80× | 0.45 GiB | 0.22 GiB | 0.14 s |

=== "Local Ryzen"

    Ryzen 5 3600 with an RTX 2060 SUPER. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (12 workers) | 70.18/s | 0.41× | 0.89 GiB | 0.04 GiB | 1.34 s |
    | Optimised PyTorch (16 workers) | 173/s | 1.00× | 1.12 GiB | 0.04 GiB | 0.79 s |
    | Forebay default | 245/s | 1.42× | 0.89 GiB | 0.16 GiB | 0.54 s |
    | Forebay primed | 1,764/s | 10.22× | 0.88 GiB | 0.22 GiB | 0.51 s |

<!-- /zoo:rates -->

## Caveats

- **Point clouds are not read.** Forebay gathers the rows of the previous sweeps. Loading
  their points, and compensating for the car's motion as `LoadPointsFromMultiSweeps` does,
  would be a `.map` stage of your own.
- **The start of a log differs.** mmdet3d uses fewer sweeps there. Forebay repeats the
  first sweep and flags it in the `*_is_pad` output.
- **Each epoch is drawn afresh.** CBGS draws its list once and uses it for every epoch.
  Forebay draws a new one per epoch, with the same expected number of uses.
- **Camera calibration is not covered.** If you add geometric augmentation, update the
  intrinsics and extrinsics yourself.

## Upstream
[open-mmlab/mmdetection3d](https://github.com/open-mmlab/mmdetection3d/tree/fe25f7a51d36e3702f961e198894580d83c4387b) at commit `fe25f7a51d36e3702f961e198894580d83c4387b` (v1.4.0).

- The "upstream default" row runs a port: mmdetection3d needs compiled CUDA extensions.
- Upstream's own machine settings: 4 workers, persistent; batches of 4 for each GPU. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| CBGS sampling | [`mmdet3d/datasets/dataset_wrappers.py`, line 64](https://github.com/open-mmlab/mmdetection3d/blob/fe25f7a51d36e3702f961e198894580d83c4387b/mmdet3d/datasets/dataset_wrappers.py#L64-L98) |
| image loading | [`mmdet3d/datasets/transforms/loading.py`, line 19](https://github.com/open-mmlab/mmdetection3d/blob/fe25f7a51d36e3702f961e198894580d83c4387b/mmdet3d/datasets/transforms/loading.py#L19-L218) |
| previous sweeps | [`mmdet3d/datasets/transforms/loading.py`, line 316](https://github.com/open-mmlab/mmdetection3d/blob/fe25f7a51d36e3702f961e198894580d83c4387b/mmdet3d/datasets/transforms/loading.py#L316-L457) |
| BGR to RGB and normalisation, on the GPU | [`mmdet3d/models/data_preprocessors/data_preprocessor.py`, line 227](https://github.com/open-mmlab/mmdetection3d/blob/fe25f7a51d36e3702f961e198894580d83c4387b/mmdet3d/models/data_preprocessors/data_preprocessor.py#L227-L300) |
| `DataLoader` settings with `CBGSDataset` | [`configs/centerpoint/centerpoint_voxel01_second_secfpn_8xb4-cyclic-20e_nus-3d.py`, line 134](https://github.com/open-mmlab/mmdetection3d/blob/fe25f7a51d36e3702f961e198894580d83c4387b/configs/centerpoint/centerpoint_voxel01_second_secfpn_8xb4-cyclic-20e_nus-3d.py#L134-L154) |

Where our loader differs from upstream's:

- Argoverse 2 ring cameras in place of nuScenes; the sampling, the BGR images and the channel swap on the GPU are upstream's
- images are read by OpenCV, mmcv's default backend, and resized to 256 x 512 in the worker as uint8 (upstream resizes in each project's own transform)
- the previous sweeps are given as rows, not read as point clouds: Forebay's batch has none
