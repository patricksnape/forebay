# Cut multiple crops for DINOv2

DINOv2 learns from images without labels. A *teacher* network sees two large crops of an image, a *student* sees those and
eight small ones, and the student learns to predict what the teacher makes of them. The student must also fill in patches
that are masked out of its large crops. This example builds that input: ten crops of each image, and the masks.

## What the original loader does { #what-the-canonical-loader-does }

`reference.py` imports the loader from [DINOv2](https://github.com/facebookresearch/dinov2), with the settings of
`ssl_default_config.yaml`.

1. **Crop.** Two *global* crops cover 32 to 100% of the image and are resized to 224 x 224. Eight *local* crops cover 5 to
   32% and are resized to 96 x 96. Each is drawn, and flipped, independently.
2. **Change the colours.** Every crop gets colour jitter and greyscale at random. The three kinds of crop differ in how often
   they are blurred, and only the second global crop is ever solarised.
3. **Mask.** The collate function masks blocks of patches in half of the global crops. The masked share is between 10 and 50%.
4. **Collate.** The crops are stacked crop by crop, the first crop of all images first.

A worker makes all ten crops on the CPU with Pillow and torchvision.

## The Forebay pipeline

```python
--8<-- "zoo/ssl_dinov2/forebay_loader.py"
```

**One source per crop.** Ten [`forebay.Image`][forebay.Image] sources read the same column. Forebay decodes the image once
and cuts every crop from it.

**Independent draws.** Images of one sample normally share their random choices, so that an image and its mask stay aligned.
A `random_group` gives a crop choices of its own
([Several crops of one image](../guides/images.md#several-crops-of-one-image)).

**Masks.** [`Pipeline.block_masks`][forebay.Pipeline.block_masks] draws the blocks. The batch has a mask for each
global crop on the GPU, and the number of masked patches in host memory.

The batch holds each crop under its name. DINOv2's model takes them stacked:

```python
global_crops = torch.cat([batch["global1"], batch["global2"]])
local_crops = torch.cat([batch[name] for name in LOCAL])
masks = torch.cat([batch["global1_mask"], batch["global2_mask"]])
```

## Checked against the original loader { #checked-against-the-canonical-loader }

Clone DINOv2 at the commit under [Upstream](#upstream), then run
`python zoo/ssl_dinov2/check.py IMAGE_FOLDER INDEX_DIR DINOV2_DIR`. `IMAGE_FOLDER` has one folder of JPEG files per class.
These results are for 500 ImageNet classes.

| | DINOv2 | Forebay |
|---|---|---|
| crop area and aspect ratio | torchvision's `RandomResizedCrop` | same distributions (Kolmogorov-Smirnov test at 1%, 5,120 global and 20,480 local crops) |
| pixels of a crop | Pillow, bicubic | 0.008 levels of 255 apart on average for the same box |
| images with colour jitter, all crops | 80% | 80% |
| images blurred: global 1, global 2, local | 0%, 90%, 50% | 0%, 90%, 50% |
| images solarised: global 1, global 2, local | 0%, 20%, 0% | 0%, 20%, 0% |
| colours of a crop | torchvision's functions | within 0.00001 for the same draws, after normalising |
| patches masked in a masked crop | 58.8 of 196 | 57.7 of 196 (same distribution) |

## Throughput

The workload is batches of 64 images: 128 global crops, 512 local crops and 128 masks, normalised and delivered to the GPU. Rates count images.
See [Performance](../performance/index.md#method) for the timing and memory measurements.

To reproduce the workload, run `python zoo/ssl_dinov2/bench.py IMAGE_FOLDER INDEX_DIR BAKE_DIR DINOV2_DIR`.

<!-- zoo:rates -->

=== "A100"

    A100 40 GB with 16 CPU cores. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (16 workers) | 617/s | 0.23× | 6.89 GiB | 0.13 GiB | 2.73 s |
    | Optimised PyTorch (16 workers) | 2,625/s | 1.00× | 3.84 GiB | 1.00 GiB | 1.13 s |
    | Forebay default | 9,851/s | 3.75× | 0.24 GiB | 0.66 GiB | 0.09 s |
    | Forebay primed | 13,742/s | 5.23× | 0.23 GiB | 0.31 GiB | 0.08 s |

=== "Local Ryzen"

    Ryzen 5 3600 with an RTX 2060 SUPER. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (10 workers) | 278/s | 0.17× | 3.11 GiB | 0.13 GiB | 3.05 s |
    | Optimised PyTorch (8 workers) | 1,595/s | 1.00× | 2.21 GiB | 0.98 GiB | 0.90 s |
    | Forebay default | 6,733/s | 4.22× | 0.23 GiB | 0.50 GiB | 0.15 s |
    | Forebay primed | 7,706/s | 4.83× | 3.26 GiB | 0.31 GiB | 1.69 s |

<!-- /zoo:rates -->

The optimised PyTorch loader is `reference_optimized.py`. Its workers decode with torchvision and cut the crops from
tensors, and the colour changes run on the GPU over whole batches.

## Caveats

- **Blur.** `DataAugmentationDINO` asks for a blur probability of 1.0 for the first global crop and 0.1 for the second.
  Its `GaussianBlur` class passes `1 - p` on, so the crops are blurred 0% and 90% of the time. The pipeline
  above does what the code does. Swap the two values if you want what the arguments say.
- **Masks.** DINOv2's collate masks exactly half of the crops in a batch and spreads their masked shares evenly from 10
  to 50%. Forebay draws both per image, so the number of masked crops varies from batch to batch.
- **Precision.** DINOv2 casts the crops to half precision in the collate. Pass `dtype=forebay.DType.FLOAT16` to
  `.transform` for the same.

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
