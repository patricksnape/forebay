# Augmentation

Augmentation runs on the GPU, on the whole batch, after decode: a crop and a flip, a colour jitter,
a normalisation and an erased box are one fused kernel launch per batch, and everything that
carries coordinates (masks, boxes, landmarks, flow) follows the geometry. Without a GPU the same
stages run on the CPU, natively, with the same draws ([On the CPU](#on-the-cpu)). This page covers
the two entry points, the op catalogue, the batch-level stages (Mixup / CutMix, Mosaic, heatmaps),
what the ordering and fusion rules are, and why a batch is reproducible. The ops' parameters are in the
[API reference](../reference/augment.md).

![Eight toy images through each stage](../assets/augment_grid.png)

Row by row: the decoded images; `RandomScaleCrop` + `HFlip` (the box, mask and three corner points
follow: the yellow box and the rings are the transformed annotations); `RandomAffine`;
`ColorJitter` + `RandomGrayscale`; `RandAugment`; blur and noise; `RandomErasing` + `Occlude`;
`Mixup` / `CutMix`; `Mosaic`. The image is made by this snippet; it needs the toy data below.

```python
--8<-- "snippets/augment_grid.py"
```

```text
original                 torch.float32 (8, 3, 128, 128)
RandomScaleCrop HFlip    torch.float32 (8, 3, 96, 96)
RandomAffine             torch.float32 (8, 3, 128, 128)
ColorJitter Grayscale    torch.float32 (8, 3, 128, 128)
RandAugment              torch.float32 (8, 3, 128, 128)
Blur Noise               torch.float32 (8, 3, 128, 128)
RandomErasing Occlude    torch.float32 (8, 3, 128, 128)
Mixup / CutMix           torch.float32 (8, 3, 128, 128) target [0.0, 0.37288275361061096, 0.6271172761917114, 0.0]
Mosaic                   torch.uint8 (8, 3, 128, 128)
```

The toy data (`data/shapes`: 64 coloured rectangles on a grid with their boxes, three corner
points, a class and a mask) is made by `docs/snippets/make_toy_shapes.py`; the annotation arrays
are attached to the batch by a small [`.map`][forebay.Pipeline.map] stage keyed by the dataset row,
as the zoo's pipelines do (see [Custom kernels and .map](kernels.md)).

## `.geometric` and `.augment`

[`Pipeline.geometric`][forebay.Pipeline.geometric] applies geometric ops only, to every target
column by its **role** ([`forebay.Role`][forebay.Role]), and leaves dtypes alone: a `uint8` image stays
`uint8`. [`Pipeline.augment`][forebay.Pipeline.augment] runs the geometric ops *and* the photometric
ones in one fused pass over the `uint8` image column and writes `float32` in `[0, 1]` (or in the
`Normalize` range; `dtype=torch.bfloat16` for another output type). In both the geometric draws are
the same, so the other targets follow the image either way.

| role | follows the geometry by |
|---|---|
| `IMAGE` | bilinear resample |
| `MASK` | nearest neighbour (labels stay labels) |
| `DEPTH` | bilinear, values kept |
| `VECTOR_FIELD` | resampled; each component scales with the resize and negates on a flip (optical flow, normals) |
| `POINTS` / `POINTS_INDEX` | coordinates mapped (continuous coordinates with pixel centres at +0.5, or integer pixel indices) |
| `BOXES` | the four corners are mapped and the enclosing box taken |
| `INTRINSICS` | camera matrices `[B, 3, 3]` updated to follow the image |
| `NONE` | untouched (labels, embeddings, text) |

Targets come from `targets={"column": forebay.Role...}`, or, without it, from the dataset's column kinds
([`forebay.kinds`][forebay.kinds] / [`forebay.set_kinds`][forebay.set_kinds]; a plain `image` column is an image).

```python
--8<-- "snippets/augment_targets.py"
```

```text
geometric: torch.uint8 (8, 3, 96, 96) | augment: torch.float32 (8, 3, 96, 96)
mask torch.uint8 (8, 96, 96) boxes (8, 1, 4) points (8, 3, 2)
same draws: True True
0 box [-47.2, 64.6, 43.2, 111.2] mask extent [0, 65, 43, 96]
1 box [-2.4, 46.6, 72.4, 94.0] mask extent [0, 47, 72, 94]
2 box [-9.9, 4.5, 61.4, 71.5] mask extent [0, 4, 61, 71]
```

Things to know:

- Points and boxes are **mapped, not clipped or dropped**: a box that leaves the crop keeps its
  mapped coordinates (the first box above starts at x = -47). Filter them in your own stage if the
  loss needs it. The mask is resampled, so it is cut at the crop.
- `HFlip(pairs=...)` swaps landmark indices on a flip (left and right eye stay left and right); without
  `pairs` points are mirrored but not re-indexed.
- All targets of a batch must have the same input size. Pass columns that are not images as
  targets; they are transformed by their role, never by the photometric ops.
- Photometric ops touch only the augmented `columns` (default `image`, or `video` after
  [`.video()`][forebay.Pipeline.video], one draw per clip). `columns=("img1", "img2")` augments
  several image columns, with `ColorJitter(asymmetric=)` for independent jitter per column (RAFT).
- What the image lane already does is not repeated here: `.image(crop=forebay.Crop.RANDOM_RESIZED, flip=True)`
  is torchvision's `RandomResizedCrop` + flip, applied during decode (see
  [Images](images.md)).

## The op catalogue

"Same" means the op's docstring states those semantics (for the torchvision ones
`forebay.augment.reference` is the per-op oracle, below); "closest" means a comparable op in that
library that was not compared parameter by parameter.

| op | what it does | same / closest |
|---|---|---|
| [`forebay.RandomScaleCrop`][forebay.RandomScaleCrop] | scale `2^U(lo, hi)`, optional per-axis stretch, random crop to `size` | RAFT `FlowAugmentor` spatial transform; (no torchvision equivalent: `RandomResizedCrop` is in the image lane) |
| [`forebay.HFlip`][forebay.HFlip], [`forebay.VFlip`][forebay.VFlip] | flip with probability `p`; `pairs=` re-indexes landmarks | torchvision `RandomHorizontalFlip` / `RandomVerticalFlip`; albumentations `HorizontalFlip` / `VerticalFlip` (closest) |
| [`forebay.RandomAffine`][forebay.RandomAffine] | rotation, translation, scale, shear about the centre; `dist=forebay.Dist.NORMAL` draws from normals (STAR / RwSa alignment) | torchvision `RandomAffine` (same, uniform); albumentations `Affine` (closest) |
| [`forebay.RandAugment`][forebay.RandAugment] | `n` ops per image from timm's 15 increasing-severity ops, PIL arithmetic, uint8 between ops | timm `rand-m9-mstd0.5-inc1` (same, except bilinear only; timm picks bilinear or bicubic) |
| [`forebay.ColorJitter`][forebay.ColorJitter] | brightness, contrast, saturation, hue, per-sample random order; `asymmetric=` | torchvision `ColorJitter` (same, v2 functional arithmetic); albumentations `ColorJitter` (closest) |
| [`forebay.RandomGrayscale`][forebay.RandomGrayscale] | gray, three channels kept | torchvision `RandomGrayscale` (same); albumentations `ToGray` (closest) |
| [`forebay.RandomGamma`][forebay.RandomGamma] | `x ** gamma`, gamma from one or several ranges | torchvision `adjust_gamma` with a drawn gamma; albumentations `RandomGamma` (closest) |
| [`forebay.GaussianBlur`][forebay.GaussianBlur] | separable Gaussian, reflect padding | torchvision `GaussianBlur` (same); albumentations `GaussianBlur` (closest) |
| [`forebay.BoxBlur`][forebay.BoxBlur] | `k x k` mean filter, `k = floor(U[lo, hi])` | OpenCV `cv2.blur` (same, reflect-101); albumentations `Blur` (closest) |
| [`forebay.RandomNoise`][forebay.RandomNoise] | uniform-noise blend or additive normal noise, clamped to `[0, 1]` | STAR / RwSa "noise fusion"; albumentations `GaussNoise` (closest, for `Dist.NORMAL`) |
| [`forebay.Normalize`][forebay.Normalize] | `(x - mean) / std` per channel; `bgr=True` writes BGR | torchvision `Normalize` (same) |
| [`forebay.RandomErasing`][forebay.RandomErasing] | one random box filled with a constant, a colour per box, or per-pixel noise | torchvision / timm `RandomErasing` (same; `EraseMode.CONST` / `RAND` / `PIXEL` are timm's `const` / `rand` / `pixel`) |
| [`forebay.Occlude`][forebay.Occlude] | `count` boxes filled with the mean colour or a constant, pixel or relative sizes | RAFT's eraser, STAR / RwSa occlusion; albumentations `CoarseDropout` (closest) |
| [`forebay.Mixup`][forebay.Mixup] | mixes each image with its partner and writes soft targets (below) | timm `Mixup` (Mixup and CutMix) |
| [`forebay.Mosaic`][forebay.Mosaic] | four images on a canvas, perspective warp, HSV gains, flip, boxes follow (below) | ultralytics `Mosaic` + `RandomPerspective` + `RandomHSV` + `RandomFlip` |
| [`forebay.Heatmaps`][forebay.Heatmaps] | Gaussian landmark heatmaps, optionally stretched along contours (below) | HRNet / STAR / RwSa heatmap encoder |

Not in the catalogue: torchvision's `AutoAugment`, `TrivialAugment` and `AugMix`, ultralytics'
`MixUp` and `CopyPaste` (not provided),
elastic and optical distortions, and any 3D op. A transform that is not here is a
[custom kernel](kernels.md) or a [`.map`][forebay.Pipeline.map] function.

Correctness is checked against torchvision itself: `forebay.augment.reference`
runs the same draws through `torchvision.transforms.v2.functional` op by op and is the oracle the
fused path must match.

```python
--8<-- "snippets/augment_oracle.py"
```

```text
max |fused - torchvision| = 4.291534423828125e-05 on values up to 2.640000104904175
ValueError: augment: ops apply in the order geometric, RandAugment, ColorJitter, RandomGrayscale, RandomGamma, GaussianBlur / BoxBlur, RandomNoise, Normalize, RandomErasing, Occlude; pass them in that order
```

## RandAugment

`forebay.RandAugment(m=9, n=2, mstd=0.5)` is timm's `rand-m9-mstd0.5-inc1`: per image, `n` ops chosen
uniformly with replacement from timm's increasing-severity set, each applied with probability `p`,
magnitude `N(m, mstd)` clipped to `[0, mmax]`, signed ops negated half the time. It works on the
image lane's `uint8` output with PIL's arithmetic, each op rounded to `uint8` like timm's PIL
pipeline. It cannot be combined with `.augment`'s geometric ops (that raises): do the crop and flip in
the lane, as timm does.

```python
pipe = (forebay.Pipeline(plan).image(size=224, scale=(0.08, 1.0))                   # RandomResizedCrop + flip
        .augment(forebay.RandAugment(m=9, mstd=0.5), forebay.Normalize(MEAN, STD),
                 forebay.RandomErasing(0.25, mode=forebay.EraseMode.PIXEL))
        .mixup(forebay.Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, label_smoothing=0.1, num_classes=1000)))
```

That is the zoo's `image_cls_timm` pipeline. Measured on the repository's benchmark box (Ryzen 5 3600,
RTX 2060 SUPER, ImageNet-500 subset, batch 256): 11,228 images/s against 1,358/s for
timm's own loader with 12 workers; forebay's number is JPEG-decode bound on the CPU, not
augmentation bound (`zoo/README.md`, `pipe.explain()` shows which).

## Mixup and CutMix

[`Pipeline.mixup`][forebay.Pipeline.mixup] mixes each image with its partner (`B - 1 - i`) and turns
the integer `label` column into **soft targets**, written to `batch["target"]` as
`float32 [B, num_classes]`; the images are mixed in place and `label` is left as it was. Use it after
`.augment` (it mixes normalised float images) and train with a loss that takes probabilities
(`F.cross_entropy(logits, batch["target"])`). The local batch must be even.

`mode` is timm's: `forebay.MixupMode.BATCH` (one draw for the batch, mixed with its flip), `PAIR` or `ELEM`
(a draw per pair or element). Mixup draws `lambda ~ Beta(mixup_alpha)`; CutMix pastes a box
(`rand_bbox` corrected to the clipped area, or `cutmix_minmax`); `switch_prob` picks between them.

```python
--8<-- "snippets/augment_mixup.py"
```

```text
mixup, one lambda per batch
  label  [0, 1, 2, 3] -> target (8, 4) rows sum to [1.0, 1.0]
  sample 0: [0.362, 0.025, 0.025, 0.588]  partner (7): 3
cutmix, one box per pair
  label  [0, 1, 2, 3] -> target (8, 4) rows sum to [1.0, 1.0]
  sample 0: [0.448, 0.025, 0.025, 0.502]  partner (7): 3
```

Sample 0 (class 0) is mixed with its partner (class 3); with label smoothing 0.1 the two other classes
keep `0.1 / 4 = 0.025`, so the first row reads `0.362 + 0.588 + 2 x 0.025 = 1`.

## Mosaic

[`Pipeline.mosaic`][forebay.Pipeline.mosaic] is ultralytics' training composition: each output is its
own image and three partners **from the same batch** on a `2s x 2s` canvas (fill 114), warped back to
`s x s` by `RandomPerspective`'s matrix (rotation, scale, shear, translation), then HSV gains and a
horizontal flip; boxes follow and are filtered by ultralytics' `box_candidates`. The input is the
letterboxed image lane plus your per-image boxes and classes:

```python
pipe = (forebay.Pipeline(plan)
        .image(crop=forebay.Crop.SHORT_EDGE, short_edge=640, max_size=640, size_divisibility=640, flip=False)
        .map(attach_boxes)                        # batch["boxes"]: per image [n, 4] xyxy, batch["cls"]: [n]
        .mosaic(forebay.Mosaic(imgsz=640)))
```

`SHORT_EDGE` needs `width` and `height` columns in the dataset (the toy data has them). The last row of
the picture above is `Mosaic(imgsz=128)`. Partners come from the batch, where ultralytics draws them
from a buffer of recently loaded images, so the composition depends on the batch (see determinism
below). Measured on the benchmark box (LVIS val2017, `imgsz` 640, Mosaic + perspective + HSV + flip, batch 16):
2,890 images/s against 416/s for ultralytics' `YOLODataset` with 4 workers; CPU JPEG decode bound
(`zoo/README.md`).

## Heatmaps

[`Pipeline.heatmaps`][forebay.Pipeline.heatmaps] renders Gaussian landmark heatmaps from a points
column **after** the geometric ops, so the heatmap and the image agree: `float32 [B, K, H / stride,
W / stride]` in `batch["heatmap"]`, one GPU kernel. `snap=True` reproduces HRNet / STAR's
integer-snapped windows exactly; `contours=` stretches points along face contours into a ridge.

```python
--8<-- "snippets/augment_heatmaps.py"
```

```text
heatmap torch.float32 (8, 3, 32, 32)  points (8, 3, 2)
peak - point, max over the batch (input pixels): 1.92
```

Here the heatmap peaks sit within 2 input pixels (half a heatmap cell) of the transformed points. The `landmarks_rwsa` zoo entry does the whole STAR / RwSa recipe (flip with the WFLW pairs, normal
`RandomAffine`, grayscale, gamma, blur, noise, occlusion, 98 heatmaps) on WFLW at 10,362 samples/s
against 309/s for the reference loader (same benchmark box, batch 32, 256x256).

## Ordering and fusion

The ops run in **one fixed order**, whatever order you list them in; listing them out of order is
an error (the message above), and each kind may appear once:

1. geometric ops (`RandomScaleCrop`, `HFlip` / `VFlip`, `RandomAffine`)
2. `RandAugment` (alone: not with geometric ops)
3. `ColorJitter`, `RandomGrayscale`, `RandomGamma`
4. `GaussianBlur` or `BoxBlur` (one of them)
5. `RandomNoise`, `Normalize`, `RandomErasing`
6. `Occlude`

What that buys: the geometric resample, the colour ops, `Normalize` and `RandomErasing` are **one
Triton pass** over the batch, per pixel in registers: the resample is bilinear with no `uint8` rounding
between it and the colour ops, and there is no intermediate image in memory. Two details of the pass:
`ColorJitter`'s contrast blends with each image's mean grey after the ops before it, so a first launch
computes per-block partial sums (no atomics: the result is bitwise reproducible); and
`GaussianBlur` needs neighbours, so with it the pass stops before `Normalize`, two separable blur
passes follow, and a last pass normalises and erases. `RandAugment` is its own stage (PIL arithmetic, op
by op, `uint8` between ops). `Mixup`, `Mosaic` and `Heatmaps` are separate stages that run in the
order you call them (`.augment(...).mixup(...)`, `.augment(...).heatmaps(...)`).

Every one of these (`.geometric`, `.augment`, `.mixup`, `.mosaic`, `.heatmaps`, `.kernel`, `.map`) is
a map stage: the batch's kernels are launched on a side CUDA stream while the previous batch is
still in your training step, and your stream waits for them before the batch is handed over. The
draws of `.augment` are made in Rust with the GIL released (one upload and the kernel launches per
batch). `pipe.explain()` ([Explain and check](../concepts/explain.md)) reports the map stages' host time
on the training loop's thread.

## Determinism

Every random number is a pure function of `(plan seed, the sample's global stream position, op, k)`
(splitmix64), made when the batch is built, never from a global RNG or a worker's. So a sample's
augmentation does not depend on its slot in the batch, the thread count, the number of ranks, or whether
the run was resumed:

```python
--8<-- "snippets/augment_determinism.py"
```

```text
same run twice:      True
resumed at step 3:   True
2 ranks == 1 rank:   True
another seed differs: True
```

Two stages depend on the batch's composition rather than on one sample: `Mosaic` takes its partners
from the local batch, and `Mixup` in `BATCH` mode draws once per local batch (keyed by its first
position), as timm's per-process random state does. They are reproducible (same plan, same rank layout,
same batches), but not invariant when you change the number of ranks. Per-sample ops are.

`forebay.augment.params(ops, seed, positions, H, W)` returns the draws themselves (crop box,
jitter factors, erase box, ...) for any positions, and `params_reference` makes them in NumPy: use them
to log or test what a sample received. Custom kernels draw from the same generator
(`forebay.kernels.rand.uniform`, see [Custom kernels](kernels.md)).

## On the CPU

A pipeline delivering to the CPU (`to_numpy()`, `to_torch("cpu")`, or no `to_*()` call) runs `.augment`
(RandAugment included), `.geometric`, `.mixup`, `.mosaic` and `.heatmaps` in Rust on the CPU: one call per
batch, the images spread over the pipeline's stage threads (each pixel through vectorised loops; AVX2 + FMA
where the CPU has them), no Python per image and no PyTorch needed. The functions behave the same on host
arrays: `forebay.augment.fused(x)` with a NumPy array or a CPU tensor returns one of the same kind.

Two settings size a CPU pipeline's work. `threads` (`to_numpy(threads=)`, or `forebay.Tuning(threads=)`; default
all cores) is each lane's decode threads, the video lane's decoders included. `forebay.Tuning(stage_threads=)`
(default all cores) is the stages' worker pool: each pipeline owns one, so two pipelines in a process do not
share workers, and direct calls of the functions outside a pipeline use one of all cores shared by the
process. The lanes decode the next batches while the stages run on this one, so the two pools run side by
side; `pipe.explain()` prints both.

The draws are the GPU stages' (the same function of seed, position and op), and so is the arithmetic, step by
step, including where the GPU kernels fuse a multiply and an add. What that gives, against the GPU stage on
the same batch:

| stage | CPU against GPU |
|---|---|
| `.geometric`: uint8 images (bilinear), masks (nearest), points, boxes, intrinsics | identical |
| `.geometric`: float targets (depth, float images; flow under `RandomAffine`) | identical; flow within float rounding (1e-7 relative) |
| RandAugment | identical, except pixels whose affine source point sits exactly on a rounding tie (a few in 10,000 at the largest shear) |
| `.mixup` (images and soft targets), `.mosaic` (images and boxes) | identical |
| `.augment`'s float ops, `.heatmaps` | within float rounding (the GPU's division, exp, log and cos are not exactly rounded); the CPU is as close to the torchvision reference as the GPU is, or closer |

User kernels (`.kernel`) are Triton code and need a GPU. On a 6-core Ryzen 5 3600 (12 threads), a batch of
64:

| stage | CPU, 1 thread | CPU, 12 threads | RTX 2060 SUPER |
|---|---|---|---|
| `.augment` 256² → 224² float32 (crop, flip, ColorJitter, grayscale, Normalize, erasing) | 1,560 img/s | 9,100 img/s | 56,000 img/s |
| the same + `GaussianBlur(23)` (p = 0.5) | 970 | 5,900 | 31,500 |
| RandAugment (n = 2) + Normalize, 224² | 1,800 | 9,800 | 44,000 |
| `.geometric` uint8 256² → 224² (crop, flip) | 1,120 | 5,700 | 55,000 |
| `.geometric` uint8 256², `RandomAffine` | 410 | 2,800 | 35,600 |
| `.mixup` float32 224² | 11,300 | 11,400 (memory bound) | 55,000 |
| `.mosaic` 640 (+ perspective, HSV) | 49 | 380 | 15,400 |
| `.heatmaps`, 17 points, 256 → 64 | 32,000 | 117,000 | 108,000 |

## Patches (3D)

For volumes, [`Pipeline.patches`][forebay.Pipeline.patches] is a lane, not an augmentation: it
samples patches the way MONAI's `RandCropByPosNegLabeld` does (a patch is centred on a foreground voxel
with odds `pos : neg`, else on a background voxel, shifted to lie inside the volume;
`ratios=` picks the centre's class instead, as `RandCropByLabelClasses`). The centres are
drawn **when planning**, so `plan_view()` lists every patch (row, class, centre, start) before a byte is read,
and a patch reads only the chunks it touches. Volumes come from `forebay.tools.ingest_volumes`
(`docs/snippets/make_toy_volumes.py` makes six small ones).

```python
--8<-- "snippets/augment_patches.py"
```

```text
planned: {'row': [5, 4, 5, 2], 'class': [0, 1, 1, 0], 'centre_d': [16, 23, 49, 41], 'start_d': [0, 7, 32, 25]}
image torch.float32 (4, 1, 32, 32, 32)  label torch.uint8 (4, 1, 32, 32, 32)
class [0, 1, 1, 0]  foreground share 0.00 0.13 0.25 0.04
```

`intensity=(a_min, a_max, b_min, b_max)` is MONAI's `ScaleIntensityRange` (and the image is then
`float32`; without it the stored dtype is kept). `Plan(window=forebay.Window(reuse=samples))` reads a volume whole
once and serves all its patches. The zoo's `medical_monai` entry (MSD spleen, `96^3 x 4` patches per
volume, batch 8) runs at 1,227 patches/s as ingested against 33/s for MONAI's `CacheDataset` with 4 workers
(benchmark box above); with nvCOMP, `Decompress.GPU` decompresses a batch's chunks in one call
(`Pipeline.patches` documents the measured range and when it pays).

There are **no 3D augmentation ops**: the ops above take 2D images and video clips (`[B, T, 3, H, W]`),
not `[B, C, D, H, W]`. Flips, rotations and intensity shifts of patches go in a
[`.map`][forebay.Pipeline.map] stage or a [custom kernel](kernels.md).
