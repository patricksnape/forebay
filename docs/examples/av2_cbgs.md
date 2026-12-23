# Driving: class-balanced grouping and sampling (mmdet3d CBGS) on Argoverse 2

Argoverse 2 stands in for nuScenes because it is public and needs no account.

## What the canonical loader does
`reference.py` ports mmdet3d's `CBGSDataset._get_sample_indices`. For each class it collects the samples that contain it, `D` samples in total over all classes. Every class then draws `int(D / C)` samples with replacement from its own list, so a sample counts once for each class it holds.

## The Forebay pipeline
The data is 4 Argoverse 2 Sensor val logs. `prepare.py` writes one row per annotated lidar sweep (628 rows), each with the nearest frames of the 7 ring cameras, indexed in place. The 14 categories become an annotation set of [`Tags`][forebay.annotations.Tags].

```python
--8<-- "zoo/av2_cbgs/forebay_loader.py"
```

- [`forebay.Balance`][forebay.Balance] with summed shares gives each sample the sum of its classes' shares, which is the CBGS weighting. Untagged samples get weight 0. The epoch size is `C x int(D / C)`.
- Each camera has its own [`forebay.Image`][forebay.Image] source, which resizes the whole frame, uncropped, to 256 x 512.
- [`forebay.Fields`][forebay.Fields] with [`forebay.RowOffsets`][forebay.RowOffsets] reads the timestamps of the previous 5 sweeps within the same log as `batch["timestamp_ns"]`. At the start of a log the missing sweeps are flagged in `batch[forebay.keys.is_pad_of("timestamp_ns")]`.

## Checked against the canonical loader
`python zoo/av2_cbgs/check.py DATA` compares 40 Forebay epochs with 40 CBGS draws.

| | CBGS | Forebay |
|---|---|---|
| epoch length | 3,332 | 3,332 |
| uses per sample vs expected (mean abs) | 0.294 (its draws) | 0.068 |
| correlation of uses | | 0.989 |
| class occurrence in the sampled set (TV) | | 0.0008 (rarest 0.6% -> 1.4%) |
| 7 cameras vs the files at the row | | 0.85 uint8 levels |
| previous sweeps within the log | | yes |

## Throughput
The workload is AV2 val with the 7 ring cameras at 256 x 512, CBGS sampling and batch 4. Figures are samples/s in steady state, the median of alternating runs, on an A100-SXM4-80GB with 16 CPU cores and 64 GiB of RAM (Modal) and the data in the page cache. "As-is" is Forebay on the data as it is, indexed in place with default settings. "Primed + tuned" is Forebay on data prepared with [`prime_for`][forebay.priming.prime_for], with settings from [`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

| loader | rate | vs canonical | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| mmdet3d path ported: CBGS + cv2 multi-view load (workers 12) | 70/s |  | 1.2 GB | 0.0 GB | 1.33 s |
| Forebay (7 image sources, DCT-scaled decode) | 381/s | x5.5 | 0.9 GB | 0.2 GB | 0.29 s |

The loader is CPU-bound on the seven large camera JPEGs per sample (13 of 16 cores, the GPU 14% busy).

## Caveats
- Lidar sweep point clouds are not read, and they are not ego-motion compensated as `LoadPointsFromMultiSweeps` does. Forebay gathers the sweep rows; loading them would be a custom map stage. At the start of a log mmdet3d uses fewer sweeps, while Forebay repeats the first sweep and flags it in `*_is_pad`.
- CBGS draws its list once for all epochs. Forebay draws once per epoch, with the same expectation.
- Camera intrinsics and extrinsics under geometric augmentation are not covered.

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
