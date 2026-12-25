# Self-supervised crops and masks (DINOv2)

## Original loader

`dinov2/data` with `ssl_default_config.yaml`, imported from a clone (Apache-2.0): `DataAugmentationDINO` (two global crops of
224 at scale 0.32 to 1, eight local crops of 96 at scale 0.05 to 0.32, bicubic; flip 0.5; ColorJitter(0.4, 0.4, 0.2, 0.1) at
0.8; greyscale at 0.2; Gaussian blur 9 with sigma 0.1 to 2; solarise at 128), `MaskingGenerator` on the 14 x 14 grid of 16-pixel
patches, and `collate_data_and_cast` (masks for exactly `int(0.5 * crops)` crops at evenly spread ratios from 0.1 to 0.5,
shuffled; crops cast to half).

Its `GaussianBlur(p)` gives torchvision's `RandomApply` the probability `1 - p`, so the blur runs on 0% of the first global
crops (`p=1.0`), 90% of the second (`p=0.1`) and 50% of the local ones. The check counts the calls.

## Forebay pipeline

Ten `Image` sources on one column, nine with a `random_group`; one `.transform` for each kind of crop; `block_masks` on the
global crops.

## Data

A folder of JPEG files, one directory per class (here 500 ImageNet classes). `check.py` and `bench.py` index it in place.
The clone:

    git clone https://github.com/facebookresearch/dinov2 DINOV2_DIR
    git -C DINOV2_DIR checkout 7764ea0f912e53c92e82eb78a2a1631e92725fc8

## Check

`python zoo/ssl_dinov2/check.py IMAGE_FOLDER INDEX_DIR DINOV2_DIR`:

| | DINOv2 | Forebay |
|---|---|---|
| crop area and aspect ratio | torchvision's `RandomResizedCrop` | same distributions (Kolmogorov-Smirnov test at 1%, 5,120 global and 20,480 local crops) |
| pixels of a crop | Pillow, bicubic | 0.008 levels of 255 apart on average for the same box |
| images with colour jitter, all crops | 80% | 80% |
| images blurred: global 1, global 2, local | 0%, 90%, 50% | 0%, 90%, 50% |
| images solarised: global 1, global 2, local | 0%, 20%, 0% | 0%, 20%, 0% |
| colours of a crop | torchvision's functions | within 0.00001 for the same draws, after normalising |
| patches masked in a masked crop | 58.8 of 196 | 57.7 of 196 (same distribution) |

It also compares the batched colour functions of `reference_optimized.py` with torchvision's, image by image.

## Throughput

`python zoo/ssl_dinov2/bench.py IMAGE_FOLDER INDEX_DIR BAKE_DIR DINOV2_DIR` compares the loaders; the
[example page](../../docs/examples/ssl_dinov2.md) has the results.

## Differences

- Whether a crop is masked, and how much of it, is drawn per image. Upstream masks exactly half of a batch's crops, at ratios
  spread evenly over the range.
- Forebay delivers float32, or half with `dtype=forebay.DType.FLOAT16`; `mask_indices_list` and `masks_weight` follow from the
  masks with two lines of torch.

## Upstream
[facebookresearch/dinov2](https://github.com/facebookresearch/dinov2/tree/7764ea0f912e53c92e82eb78a2a1631e92725fc8) at commit `7764ea0f912e53c92e82eb78a2a1631e92725fc8` (commit of 2026-06-03; no releases).

- The "upstream default" row runs its transform, mask generator, sampler, collate and `DataLoader`, imported from a clone.
- Upstream's own machine settings: 10 workers, batches of 64 images, `prefetch_factor` 2 (torch's default). The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| crops and colour changes | [`dinov2/data/augmentations.py`, line 19](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/data/augmentations.py#L19-L118) |
| blur probability | [`dinov2/data/transforms.py`, line 12](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/data/transforms.py#L12-L21) |
| block masks | [`dinov2/data/masking.py`, line 11](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/data/masking.py#L11-L86) |
| collate | [`dinov2/data/collate.py`, line 10](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/data/collate.py#L10-L49) |
| `DataLoader` | [`dinov2/data/loaders.py`, line 176](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/data/loaders.py#L176-L232) |
| crop, mask and loader settings | [`dinov2/configs/ssl_default_config.yaml`, line 62](https://github.com/facebookresearch/dinov2/blob/7764ea0f912e53c92e82eb78a2a1631e92725fc8/dinov2/configs/ssl_default_config.yaml#L62-L67) |

Where our loader differs from upstream's:

- the images are read by torchvision's `ImageFolder`; upstream's `ImageNet` class needs the file lists of that dataset
