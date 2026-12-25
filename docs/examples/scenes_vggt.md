# Train VGGT on scenes of posed frames

VGGT looks at several photos of a scene and predicts, in one pass, where each camera was and how far away every pixel is.
It trains on *scenes*: a few frames of one scene, each with its depth map and its camera. The number of frames and the shape of
the images change from step to step.

## What the original loader does { #what-the-canonical-loader-does }

`reference.py` imports the loader from [VGGT](https://github.com/facebookresearch/vggt), with the settings of
`training/config/default.yaml`.

1. **Choose the step.** Every batch draws one number of frames, from 2 to 24, and one aspect ratio, from 0.33 to 1. It holds as
   many scenes as 48 images allow, so the model's memory use stays level.
2. **Crop.** Each image is cropped around its camera's principal point at a random scale, and resized to 518 pixels wide.
   Its depth map is cropped the same way, and the camera's intrinsics are updated.
3. **Lift.** Each depth pixel becomes a 3D point, both as its camera sees it and in the scene's coordinates.
4. **Change the colours.** In 70% of scenes, all frames change alike. In the others, each frame changes on its own.

All of it runs on the CPU, in the `DataLoader`'s workers.

## The Forebay pipeline

```python
--8<-- "zoo/scenes_vggt/forebay_loader.py"
```

**A sample is several rows.** The dataset has one row per frame, with a `scene` column.
[`RandomRows`][forebay.RandomRows] makes a sample of random frames of one scene, and `max_rows` limits the images of a step.
VGGT draws the frames with replacement, so a sample can hold one twice, and `replacement=True` does the same.
Every key of the batch starts with the axes `[scenes, frames]`.

**One shape per step.** [`RandomSize`][forebay.RandomSize] draws the step's image shape, and a sizing transform whose size is
`None` takes it.

**Crops at the principal point.** `at=forebay.Point("cx", "cy")` centres the crop on two columns of the dataset, and
`ratio=None` keeps the output's shape ([Crops around a point](../guides/images.md#crops-around-a-point)).

**Depth and cameras follow.** The depth map has `Role.DEPTH`, so it takes the image's crop and keeps its values. The
intrinsics have `Role.INTRINSICS`, and always describe the image in the batch.

**Colours of a whole scene.** `same_in_sample=0.7` gives the frames of a scene the same colour changes seven times in ten.

**3D points on the GPU.** `points` is a [`.map`][forebay.Pipeline.map] function of PyTorch code. It gets the batch with both
axes, and lifts the depth of all 48 images at once.

## Checked against the original loader { #checked-against-the-canonical-loader }

Clone VGGT at the commit under [Upstream](#upstream). `prepare.py` indexes scenes of
[WildRGB-D](https://github.com/wildrgbd/wildrgbd) where they are. Then run
`python zoo/scenes_vggt/check.py SCENES_DIR INDEX_DIR VGGT_DIR`. These results are for 20 scenes.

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

Each batch has up to 48 images, 518 pixels wide, with their depth, cameras and 3D points on the GPU. Rates count images,
not scenes. The machine had a Ryzen 5 3600 (6 cores) and an RTX 2060 SUPER, and the data was in the page cache. "Primed"
reads a copy prepared with [`prime_for`][forebay.priming.prime_for]. "Tuned" uses the settings that
[`forebay.tune`][forebay.tune] found. To reproduce, run
`python zoo/scenes_vggt/bench.py SCENES_DIR INDEX_DIR BAKE_DIR VGGT_DIR`.

| loader | rate | vs original | RAM added | first batch |
|---|---|---|---|---|
| VGGT (8 workers) | 41/s | | 7.6 GB | 14.6 s |
| PyTorch, optimised (12 workers) | 403/s | x9.8 | 2.7 GB | 4.9 s |
| Forebay as-is (PNG files) | 1,578/s | x38.3 | 1.1 GB | 0.55 s |
| Forebay tuned | 1,598/s | x38.8 | 1.0 GB | 0.54 s |
| Forebay primed + tuned | 2,613/s | x63.4 | 0.9 GB | 0.50 s |

The optimised PyTorch loader is `reference_optimized.py`. Its workers read, crop and resize with OpenCV in one step, and the
3D points and colour changes run on the GPU over whole batches.

As-is, decoding PNG files keeps the CPU busy. The primed copy stores the images in FBZC, Forebay's lossless format, which
the GPU decompresses. The depth maps stay PNG.

## Caveats

- **Epochs.** Forebay reads every scene once per epoch. VGGT draws a random scene for each sample.
- **Crop size.** VGGT cuts each side by a random share, crops, resizes with a random margin and crops again. The pipeline
  above draws the box's area once. Its share of the largest possible box has the same quantiles to within 0.03.
- **Licence.** VGGT's code is under Meta's VGGT License, which is not an open source licence. Read it before you use the code.
  The example imports it from your clone and copies nothing.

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
