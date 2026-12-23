# Image classification: the timm ImageNet recipe

## What the canonical loader does
`reference.py` uses timm's own classes. The transform is `create_transform(224, is_training=True, auto_augment='rand-m9-mstd0.5-inc1', re_prob=0.25, re_mode='pixel', interpolation='bicubic')`: RandomResizedCrop and flip, RandAugment, ToTensor, Normalize and RandomErasing. On the batch, `Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, label_smoothing=0.1)` follows.

## The Forebay pipeline
```python
--8<-- "zoo/image_cls_timm/forebay_loader.py"
```

- [`forebay.Image`][forebay.Image] with `RandomResizedCrop` and `HFlip` does the random resized crop, with scale (0.08, 1) and ratio (3/4, 4/3), and the flip while decoding.
- [`forebay.RandAugment`][forebay.RandAugment], at magnitude 9 with std 0.5, runs timm's 15 ops on the decoded uint8 crops. Triton kernels reproduce PIL's arithmetic, and the affine ops sample as Pillow does.
- [`forebay.Normalize`][forebay.Normalize] and [`forebay.RandomErasing`][forebay.RandomErasing] run in the fused kernels after RandAugment. Erasing fills with per-pixel noise, which is timm's default mode.
- [`Pipeline.mixup`][forebay.Pipeline.mixup] with [`forebay.Mixup`][forebay.Mixup] mixes the batch and returns the soft targets. It does Mixup and CutMix in batch, pair and element modes.

## Checked against the canonical loader
`python zoo/image_cls_timm/check.py IMAGE_LANCE` compares every random decision with the one timm recorded, and compares the pixels.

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

## Throughput
The workload is ImageNet-500 with RandAugment, erasing and mixup at batch 256. Figures are samples/s in steady state, the median of alternating runs, on an A100-SXM4-80GB with 16 CPU cores and 64 GiB of RAM (Modal) and the data in the page cache. "As-is" is Forebay on the data as it is, indexed in place with default settings. "Primed + tuned" is Forebay on data prepared with [`prime_for`][forebay.priming.prime_for], with settings from [`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

| loader | rate | vs canonical | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| timm DataLoader (workers 12) | 2,069/s |  | 6.2 GB | 0.4 GB | 2.34 s |
| Forebay as-is (JPEG folder) | 15,102/s | x7.3 | 0.6 GB | 1.1 GB | 0.40 s |
| Forebay primed | 29,454/s | x14.2 | 0.9 GB | 0.4 GB | 0.26 s |
| Forebay primed + tuned | 29,179/s | x14.1 | 0.9 GB | 0.6 GB | 0.89 s |

JPEG decode on the CPU is the limit: as-is the decode threads use 9 of the 16 cores, primed all of them, with the GPU 65% busy.

## Caveats
- timm picks bilinear or bicubic at random for each geometric RandAugment op. Forebay uses bilinear.
- The RandomResizedCrop pixels differ. timm resizes the decoded image with PIL bicubic, while Forebay decodes at a reduced DCT scale and resizes on the GPU. The crop distribution is the same, but the pixels are not.
- Pillow 10 and later reject `PosterizeIncreasing` at magnitude 10 (0 bits). There timm raises an error and Forebay outputs black.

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
