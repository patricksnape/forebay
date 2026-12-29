# Scenes of posed frames with depth (VGGT)

## Original loader

`training/data` with `training/config/default.yaml`, imported from a clone: `DynamicBatchSampler` draws a number of frames
(2 to 24) and an aspect ratio (0.33 to 1.00) for every batch, and fills it with as many scenes as 48 images allow. For each
frame, `process_one_image` crops the image, its depth map and its camera about the principal point at a random scale, resizes
them to 518 pixels wide, and lifts the depth into camera and world points. `ComposedDataset` then changes the colours, for 70%
of the scenes with one draw for all frames.

The clone is under Meta's [VGGT License](https://github.com/facebookresearch/vggt/blob/main/LICENSE.txt), which is not an open
source licence. This repository holds none of its code.

## Forebay pipeline

`Plan(units=RandomRows("scene", count=(2, 24), max_rows=48, replacement=True), batching=RandomSize(shapes))`, one `RandomResizedCrop` at the
principal point that the depth map and the intrinsics follow, `ColorJitter` and `RandomGrayscale` with `same_in_sample=0.7`, and
a fused Triton `.kernel(unproject_kernel())` that lifts the depth into `depth_m`, `camera_points`, `world_points`, and `valid` on the GPU.

## Data

Scenes of [WildRGB-D](https://github.com/wildrgbd/wildrgbd): 640 x 480 PNG images, 16-bit PNG depth maps in millimetres, one
camera file and one pose file per scene. The figures here are for 20 scenes of its `cellphone` category (7,209 frames).

    git clone https://github.com/facebookresearch/vggt VGGT_DIR
    git -C VGGT_DIR checkout a288dd0f14786c93483e45524328726ab7b1b4ce
    python zoo/scenes_vggt/prepare.py SCENES_DIR OUT

`prepare.py` leaves the images where they are. It writes the cameras of each scene to a file, works out the depth above which
VGGT drops a pixel (the 98th percentile of each map), and indexes one row per frame in `OUT/index`.

## Check

`python zoo/scenes_vggt/check.py SCENES_DIR OUT/index VGGT_DIR`:

| | VGGT | Forebay |
|---|---|---|
| frames per scene, image height | 2 to 24, 168 to 518 | same distributions (total variation 0.03, that of sampling noise) |
| scenes per step | 48 // frames | the same |
| repeated frames per scene | 0.126 | 0.129 |
| crop's share of the largest box that fits | 0.73 on average | 0.74 on average, quantiles within 0.03 |
| pixels of a crop | Pillow, bicubic | 0.13 levels of 255 apart on average for the same box |
| depth | the nearest stored value, 0 above the 98th percentile | the same but for 0.003% of pixels, where the nearest value is a tie |
| 3D points | `depth_to_world_coords_points` | within 0.0005 mm for the same depth and camera |
| images with colour jitter, greyscale | 90%, 5% | 90%, 5% |
| scenes whose frames change alike | 70% | 70% |
| one frame's points against another frame's depth | 2.5 mm (median) | 2.5 mm (median) |

## Throughput

`python zoo/scenes_vggt/bench.py SCENES_DIR OUT/index BAKE_DIR VGGT_DIR` compares the loaders; the
[example page](../../docs/examples/scenes_vggt.md) has the A100 results.

With the fused Triton `unproject_kernel` (`31900cd0`) on Ryzen 5 3600 (12 cores), RTX 2060 SUPER (8 GB), `ZOO_QUICK=1`, warm cache:

| | images/s | RAM / VRAM | first batch (warm) |
|---|---:|---:|---:|
| upstream default (8 w, pf 2) | 44 | 8.0 / 1.8 GB | 14.82 s |
| optimized torch (12 w, pf 4) | 360 (×8.19) | 4.6 / 2.3 GB | 6.66 s |
| forebay default | 1,544 (×35.12) | 2.8 / 1.9 GB | 0.72 s |
| forebay primed (`image.staging_buffers=8`) | **2,545** (×57.89 vs up / ×7.06 vs opt) | 2.9 / 2.2 GB | 0.63 s |

Before the Triton kernel, `.map(points)` measured `1,454` as-is / `1,709` primed images/s on the same machine (`+8.4%` as-is, `+43.2%` primed in paired runs).

## Differences

- An epoch of forebay reads every scene once. Upstream draws scenes at random.
- The crop's size is one uniform draw. Upstream's follows from a cut of each side and a margin after resizing, whose shares of
  the largest box have the same quantiles to within 0.03.
- Upstream moves its crops to whole pixels. Forebay's boxes are not rounded, and the intrinsics follow them exactly.

## Upstream
[facebookresearch/vggt](https://github.com/facebookresearch/vggt/tree/a288dd0f14786c93483e45524328726ab7b1b4ce) at commit `a288dd0f14786c93483e45524328726ab7b1b4ce` (commit of 2026-05-18; no releases).

- The "upstream default" row runs its samplers, dataset base class, crops, colour changes and `DataLoader`, imported from a clone.
- Upstream's own machine settings: 8 workers, at most 48 images a batch, `prefetch_factor` 2 (torch's default). The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| frames and aspect ratio of a step | [`training/data/dynamic_dataloader.py`, line 94](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/data/dynamic_dataloader.py#L94-L196) |
| `DataLoader` | [`training/data/dynamic_dataloader.py`, line 17](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/data/dynamic_dataloader.py#L17-L91) |
| crop, resize and 3D points of a frame | [`training/data/base_dataset.py`, line 115](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/data/base_dataset.py#L115-L235) |
| crop about the principal point | [`training/data/dataset_util.py`, line 26](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/data/dataset_util.py#L26-L158) |
| depth percentile | [`training/data/dataset_util.py`, line 261](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/data/dataset_util.py#L261-L314) |
| colour changes | [`training/data/augmentation.py`, line 11](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/data/augmentation.py#L11-L72) |
| colours shared by a scene | [`training/data/composed_dataset.py`, line 123](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/data/composed_dataset.py#L123-L131) |
| settings | [`training/config/default_dataset.yaml`, line 13](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/config/default_dataset.yaml#L13-L45) |
| image size | [`training/config/default.yaml`, line 5](https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/config/default.yaml#L5-L11) |

Where our loader differs from upstream's:

- the scenes are WildRGB-D's, read by a dataset class of ours on upstream's `BaseDataset`; upstream ships classes for Co3D and Virtual KITTI
- `hydra.utils.instantiate` is a stand-in of ours when Hydra is not installed
