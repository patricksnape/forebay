# Image classification: timm ImageNet recipe (RandAugment + RandomErasing + Mixup / CutMix)

Canonical (timm, its own classes in reference.py): `create_transform(224, is_training=True,
auto_augment='rand-m9-mstd0.5-inc1', re_prob=0.25, re_mode='pixel', interpolation=forebay.Interpolation.BICUBIC)`
(RandomResizedCrop + flip, RandAugment, ToTensor, Normalize, RandomErasing) and
`Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, label_smoothing=0.1)`.

forebay: `forebay.Pipeline(plan, forebay.Image()).transform(forebay.RandomResizedCrop(224, scale=(0.08, 1.0)), forebay.HFlip())` (crop + flip on
decode), then `.transform(forebay.RandAugment(m=9, mstd=0.5), forebay.Normalize(...), forebay.RandomErasing(0.25,
(0.02, 1/3), (0.3, 1/0.3), mode=forebay.EraseMode.PIXEL))
.mixup(forebay.Mixup(0.8, 1.0, label_smoothing=0.1, num_classes=C))`.

Check (`python zoo/image_cls_timm/check.py IMAGE_LANCE`): every random decision against timm's own
recorded ones, and the pixels.
| | timm | forebay |
|---|---|---|
| RandAugment op choice (15 ops) | | TV 0.009 |
| ops applied (p 0.5) | 0.502 | 0.494 |
| magnitudes N(9, 0.5) | mean 8.99 | 8.99 (KS 0.009 < 0.016) |
| pixels vs timm's PIL ops on the same crop | | max 1 level, none off by more |
| erasing rate / area | 0.257 | 0.248 (area KS 0.018 < 0.032) |
| CutMix share | 0.500 | 0.495 |
| mixup / CutMix lambdas | | KS 0.008 / 0.009 |
| soft targets | | [B, 1000], rows sum to 1 |

Gaps found and fixed (this entry): fused affine (RandomAffine; RandAugment's Rotate / Shear /
Translate), RandAugment's 15 ops with PIL's arithmetic (Triton; Pillow's affine sampling measured:
edge-clamped taps, fill outside [-0.5, size - 0.5), truncation), RandomErasing modes rand / pixel
(timm's default), Mixup / CutMix (batch / pair / elem).

Open:
- timm picks bilinear or bicubic per geometric RandAugment op at random; forebay bilinear.
- RandomResizedCrop pixels: timm resizes with PIL bicubic on the decoded image; forebay's engine
  decodes at a reduced DCT scale and resizes on the GPU (same crop distribution, not same pixels).
- Pillow >= 10 rejects PosterizeIncreasing at magnitude 10 (0 bits): timm raises; forebay black.
- Throughput: bench.py written; run on a quiet GPU.
