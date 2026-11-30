# Image classification: the timm ImageNet recipe

## What the canonical loader does
`reference.py` uses timm's own classes. The transform is `create_transform(224, is_training=True, auto_augment='rand-m9-mstd0.5-inc1', re_prob=0.25, re_mode='pixel', interpolation='bicubic')`: RandomResizedCrop and flip, RandAugment, ToTensor, Normalize and RandomErasing. On the batch, `Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, label_smoothing=0.1)` follows.

## The forebay pipeline
```python
--8<-- "zoo/image_cls_timm/forebay_loader.py"
```

- [`Pipeline.image`][forebay.Pipeline.image] does the random resized crop, with scale (0.08, 1) and ratio (3/4, 4/3), and the flip while decoding.
- [`forebay.RandAugment`][forebay.RandAugment], at magnitude 9 with std 0.5, runs timm's 15 ops on the decoded uint8 crops. Triton kernels reproduce PIL's arithmetic, and the affine ops sample as Pillow does.
- [`forebay.Normalize`][forebay.Normalize] and [`forebay.RandomErasing`][forebay.RandomErasing] run in the fused kernels after RandAugment. Erasing fills with per-pixel noise, which is timm's default mode.
- [`Pipeline.mixup`][forebay.Pipeline.mixup] with [`forebay.Mixup`][forebay.Mixup] mixes the batch and returns the soft targets. It does Mixup and CutMix in batch, pair and element modes.

## Checked against the canonical loader
`python zoo/image_cls_timm/check.py IMAGE_LANCE` compares every random decision with the one timm recorded, and compares the pixels.

| | timm | forebay |
|---|---|---|
| RandAugment op choice (15 ops) | | TV 0.009 |
| ops applied (p 0.5) | 0.502 | 0.494 |
| magnitudes N(9, 0.5) | mean 8.99 | 8.99 (KS 0.009 < 0.016) |
| pixels vs timm's PIL ops on the same crop | | max 1 level |
| erasing rate / area | 0.257 | 0.248 (area KS 0.018 < 0.032) |
| CutMix share | 0.500 | 0.495 |
| mixup / CutMix lambdas | | KS 0.008 / 0.009 |
| soft targets | | `[B, 1000]`, rows sum to 1 |

## Throughput
The workload is ImageNet-500 with RandAugment, erasing and mixup at batch 256. Figures are samples/s in steady state, the median of alternating runs, on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads) and the data in the page cache. "As-is" is forebay on the data as it is, indexed in place with default settings. "Primed + tuned" is forebay on data prepared with [`prime_for`][forebay.prime_for], with settings from [`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

| canonical (timm, 12 workers) | as-is | primed + tuned |
|---|---|---|
| 1,358/s | 11,228/s (x8.3) | 17,772/s (x13.1) |

JPEG decode on the CPU is the limit.

## Caveats
- timm picks bilinear or bicubic at random for each geometric RandAugment op. forebay uses bilinear.
- The RandomResizedCrop pixels differ. timm resizes the decoded image with PIL bicubic, while forebay decodes at a reduced DCT scale and resizes on the GPU. The crop distribution is the same, but the pixels are not.
- Pillow 10 and later reject `PosterizeIncreasing` at magnitude 10 (0 bits). There timm raises an error and forebay outputs black.
