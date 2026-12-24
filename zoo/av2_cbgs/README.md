# Driving: mmdet3d CBGS on Argoverse 2 (nuScenes stand-in: public, no account)

## Original loader

mmdet3d's `CBGSDataset._get_sample_indices`, ported in `reference.py`. Per class the samples
containing it (D in total); every class draws int(D / C) samples with replacement from its own, so a
sample counts once per class it holds.

## Forebay pipeline

`Plan(weights=forebay.Balance("cats", multi=forebay.Multi.SUM), epoch_size=C x int(D / C))`, 7
`forebay.Image(camera)` sources, `forebay.Fields("timestamp_ns", rows=forebay.RowOffsets(range(-5, 1),
group="log"))` (the lidar times of the 5 previous sweeps in the log and the sweep's own).

## Data

4 Argoverse 2 Sensor val logs, `prepare.py`: one row per annotated lidar sweep (628) with the
7 ring cameras' nearest frames, its log and lidar time `timestamp_ns`, indexed in place, categories (14) as an
annotation Tags set.

## Check

`python zoo/av2_cbgs/check.py DATA`, 40 epochs vs 40 CBGS draws:

| | CBGS | Forebay |
|---|---|---|
| epoch length | 3,332 | 3,332 |
| uses per sample vs expected (mean abs) | 0.294 (its draws) | 0.068 |
| correlation of uses | | 0.989 |
| class occurrence in the sampled set (TV) | | 0.0008 (rarest 0.6% -> 1.4%) |
| 7 cameras vs the files at the row | | 0.85 uint8 levels |
| previous sweeps within the log (their times map to the rows before, the current last) | | yes |

## Throughput

`python zoo/av2_cbgs/bench.py DATA_DIR PRIMED_DIR` compares the loaders.
[Performance](../../docs/performance/index.md) has the results.

## Differences

- mmdet3d reads the previous sweeps' point clouds and compensates them for ego motion (LoadPointsFromMultiSweeps).
  Forebay gathers the sweeps' lidar times; reading the points is a `.python()` stage you add.
- mmdet3d uses fewer sweeps at a log's start. Forebay repeats the first, marked by `*_is_pad`.
- CBGS draws its list once for all epochs, Forebay once per epoch. The expectation is the same.
- A sample without a tag has weight 0, and a tag counts once per sample.
- The entry does not cover camera intrinsics and extrinsics under geometric augmentation.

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
