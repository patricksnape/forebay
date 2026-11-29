# Image classification: the timm ImageNet recipe

## What the canonical loader does
timm (its own classes in `reference.py`): `create_transform(224, is_training=True, auto_augment='rand-m9-mstd0.5-inc1', re_prob=0.25, re_mode='pixel', interpolation='bicubic')`, i.e. RandomResizedCrop + flip, RandAugment, ToTensor, Normalize, RandomErasing; and `Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, label_smoothing=0.1)` on the batch.

## The forebay pipeline
```python
--8<-- "zoo/image_cls_timm/forebay_loader.py"
```

- [`Pipeline.image`][forebay.Pipeline.image] does the random resized crop (scale (0.08, 1), ratio (3/4, 4/3)) and flip while decoding.
- [`forebay.RandAugment(m=9, mstd=0.5)`][forebay.RandAugment] runs timm's 15 ops on the decoded uint8 crops with PIL's arithmetic (Triton kernels; the affine ops sample as Pillow does).
- [`forebay.Normalize`][forebay.Normalize] and [`forebay.RandomErasing`][forebay.RandomErasing] (`mode=forebay.EraseMode.PIXEL`, timm's default) run in the fused kernels after RandAugment.
- [`Pipeline.mixup`][forebay.Pipeline.mixup] with [`forebay.Mixup`][forebay.Mixup] mixes the batch (Mixup and CutMix, batch / pair / element modes) and returns the soft targets.

## Checked against the canonical loader
`python zoo/image_cls_timm/check.py IMAGE_LANCE` compares every random decision against timm's recorded ones, and the pixels.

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
ImageNet-500, RandAugment + erasing + mixup, batch 256. Measured on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads), data in the page cache, samples/s in steady state (median of alternating runs). "As-is" is forebay on the data as it is (indexed in place, default settings); "baked + tuned" is forebay on data prepared with [`bake_for`][forebay.bake_for] and settings from [`tune`][forebay.tune]. Method: [Performance](../performance/index.md).

| canonical (timm, 12 workers) | as-is | baked + tuned |
|---|---|---|
| 1,358/s | 11,228/s (x8.3) | 17,772/s (x13.1) |

JPEG decode on the CPU is the limit.

## Caveats
- timm picks bilinear or bicubic per geometric RandAugment op at random; forebay uses bilinear.
- RandomResizedCrop pixels: timm resizes the decoded image with PIL bicubic; forebay decodes at a reduced DCT scale and resizes on the GPU (same crop distribution, not the same pixels).
- Pillow 10 and later reject `PosterizeIncreasing` at magnitude 10 (0 bits): timm raises, forebay outputs black.
