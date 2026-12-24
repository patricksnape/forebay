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

The workload is 500 ImageNet classes with RandAugment, erasing and Mixup, in batches
of 256. Rates are samples per second in steady state, each the median of alternating runs.
The machine had an A100-SXM4-80GB, 16 CPU cores and 64 GiB of RAM (Modal), and the data
was in the page cache. "As-is" reads the source files in place with the default settings.
"Primed" reads a copy of the data prepared with [`prime_for`][forebay.priming.prime_for].
"Tuned" uses the settings that [`tune`][forebay.tune] measured on this machine.
[Performance](../performance/index.md) describes the method.

| loader | rate | vs original | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| timm DataLoader (workers 12) | 2,069/s |  | 6.2 GB | 0.4 GB | 2.34 s |
| Forebay as-is (JPEG folder) | 15,102/s | x7.3 | 0.6 GB | 1.1 GB | 0.40 s |
| Forebay primed | 29,454/s | x14.2 | 0.9 GB | 0.4 GB | 0.26 s |
| Forebay primed + tuned | 29,179/s | x14.1 | 0.9 GB | 0.6 GB | 0.89 s |

Decoding JPEG on the CPU is the limit. As-is, the decode threads use 9 of the 16 cores.
With the primed copy they use all 16, and the GPU is 65% busy.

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
