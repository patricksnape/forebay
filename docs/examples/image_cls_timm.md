# Classify images with timm { #image-classification-the-timm-imagenet-recipe }

Many ImageNet recipes use the same strong augmentation from timm: random crops,
RandAugment, random erasing, then Mixup or CutMix over the batch. It costs a lot of CPU
time in a `DataLoader`. This example runs the same policy in Forebay's kernels.

## What the original loader does { #what-the-canonical-loader-does }

`reference.py` uses timm's own classes. The transform for each image is

```python
create_transform(
    224,
    is_training=True,
    auto_augment="rand-m9-mstd0.5-inc1",
    re_prob=0.25,
    re_mode="pixel",
    interpolation="bicubic",
)
```

It does a random resized crop and a flip, RandAugment, `ToTensor`, `Normalize` and random
erasing. `Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, label_smoothing=0.1)` then mixes the
batch.

## The Forebay pipeline

```python
--8<-- "zoo/image_cls_timm/forebay_loader.py"
```

Follow an image through the pipeline.

1. [`forebay.Image`][forebay.Image] crops it while decoding. The crop has a scale of
   (0.08, 1) and an aspect ratio of (3/4, 4/3). `HFlip` mirrors half of the crops.
2. [`forebay.RandAugment`][forebay.RandAugment] runs timm's 15 operations on the `uint8`
   crop, at magnitude 9 with a standard deviation of 0.5. Triton kernels reproduce PIL's
   arithmetic, and the affine operations sample as Pillow does.
3. [`forebay.Normalize`][forebay.Normalize] and
   [`forebay.RandomErasing`][forebay.RandomErasing] follow in the same fused kernels.
   Erasing fills its box with noise that differs for each pixel, timm's `pixel` mode.
4. [`Pipeline.mixup`][forebay.Pipeline.mixup] mixes the images of the batch and returns
   soft targets. [`forebay.Mixup`][forebay.Mixup] covers Mixup and CutMix in timm's batch,
   pair and element modes.

## Checked against the original loader { #checked-against-the-canonical-loader }

`python zoo/image_cls_timm/check.py IMAGE_LANCE` compares every random decision with the
ones timm recorded, and then the pixels.

| | timm | Forebay |
|---|---|---|
| RandAugment op choice (15 ops) | | TV 0.009 |
| ops applied (p 0.5) | 0.502 | 0.494 |
| magnitudes N(9, 0.5) | mean 8.99 | 8.99 (KS 0.009 < 0.016) |
| pixels vs timm's PIL ops on the same crop | | max 1 level |
| erasing rate / area | 0.257 | 0.248 (area KS 0.018 < 0.032) |
| CutMix share | 0.500 | 0.495 |
| mixup / CutMix lambdas | | KS 0.008 / 0.009 |
| soft targets | | `[B, 1000]`, rows sum to 1 |

TV and KS both measure how far apart two distributions are, and are 0 when they match. TV
is the total variation distance, and KS the largest gap between the cumulative
distributions. The number after `<` is the limit for the check to pass.

## Throughput

The workload is 500 ImageNet classes with RandAugment, erasing and Mixup, in batches of 256.
See [Performance](../performance/index.md#method) for the timing and memory measurements.

<!-- zoo:rates -->

=== "A100"

    A100 40 GB with 16 CPU cores. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (21 workers) | 3,776/s | 0.91× | 4.10 GiB | 0.48 GiB | 2.39 s |
    | Optimised PyTorch (16 workers) | 4,162/s | 1.00× | 3.11 GiB | 0.48 GiB | 1.59 s |
    | Forebay default | 23,243/s | 5.58× | 0.59 GiB | 0.72 GiB | 0.14 s |
    | Forebay primed | 27,620/s | 6.64× | 3.39 GiB | 0.53 GiB | 0.47 s |

=== "Local Ryzen"

    Ryzen 5 3600 with an RTX 2060 SUPER. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (12 workers) | 2,165/s | 0.82× | 1.53 GiB | 0.47 GiB | 2.42 s |
    | Optimised PyTorch (16 workers) | 2,627/s | 1.00× | 2.06 GiB | 0.47 GiB | 2.80 s |
    | Forebay default | 16,140/s | 6.14× | 0.58 GiB | 0.72 GiB | 0.22 s |
    | Forebay primed | 17,715/s | 6.74× | 3.39 GiB | 0.72 GiB | 1.76 s |

<!-- /zoo:rates -->

## Caveats

- **Interpolation.** For each geometric operation of RandAugment, timm picks bilinear or
  bicubic at random. Forebay always uses bilinear.
- **Crop pixels.** The crops follow the same distribution, but their pixels differ. timm
  decodes the whole image and resizes with PIL's bicubic filter. Forebay decodes at a
  reduced DCT scale and resizes on the GPU.
- **Posterize at the highest magnitude.** Pillow 10 and later reject `PosterizeIncreasing`
  at magnitude 10, which keeps 0 bits. timm raises an error there, and Forebay returns a
  black image.

## Upstream
[huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models/tree/43b549bfe9d680bc94284cfd0b611152d18e97d7) at commit `43b549bfe9d680bc94284cfd0b611152d18e97d7` (v1.0.31, installed).

- The "upstream default" row runs timm's `create_loader`, imported.
- Upstream's own machine settings: 4 workers (`train.py`), prefetcher on, uint8 batches normalised on the GPU, workers persist. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| training transforms | [`timm/data/transforms_factory.py`, line 65](https://github.com/huggingface/pytorch-image-models/blob/43b549bfe9d680bc94284cfd0b611152d18e97d7/timm/data/transforms_factory.py#L65-L270) |
| uint8 collate | [`timm/data/loader.py`, line 31](https://github.com/huggingface/pytorch-image-models/blob/43b549bfe9d680bc94284cfd0b611152d18e97d7/timm/data/loader.py#L31-L67) |
| mixup collate | [`timm/data/mixup.py`, line 229](https://github.com/huggingface/pytorch-image-models/blob/43b549bfe9d680bc94284cfd0b611152d18e97d7/timm/data/mixup.py#L229-L356) |
| prefetcher: normalise and erase on the GPU | [`timm/data/loader.py`, line 82](https://github.com/huggingface/pytorch-image-models/blob/43b549bfe9d680bc94284cfd0b611152d18e97d7/timm/data/loader.py#L82-L180) |
| `DataLoader` and its defaults | [`timm/data/loader.py`, line 223](https://github.com/huggingface/pytorch-image-models/blob/43b549bfe9d680bc94284cfd0b611152d18e97d7/timm/data/loader.py#L223-L487) |
| `train.py`'s workers | [`train.py`, line 461](https://github.com/huggingface/pytorch-image-models/blob/43b549bfe9d680bc94284cfd0b611152d18e97d7/train.py#L461-L462) |
| `train.py`'s call | [`train.py`, line 1088](https://github.com/huggingface/pytorch-image-models/blob/43b549bfe9d680bc94284cfd0b611152d18e97d7/train.py#L1088-L1104) |

Where our loader differs from upstream's:

- the augmentation settings are timm's published ones for ViT training, passed as arguments; `train.py`'s own defaults are lighter
- `pin_memory=True` and a tuned `prefetch_factor`, which `create_loader` has no argument for
- Posterize to 0 bits returns black: Pillow 10 and later raise where older versions did that, which stops a worker
