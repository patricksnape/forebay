# Transforms

[`Pipeline.transform`][forebay.Pipeline.transform] takes one chain of transforms, in the order they apply,
as torchvision's `transforms.Compose` does. A chain over images opens with the sizing transforms, which run
inside the decoder ([Images](images.md#sizing-and-cropping)). The rest run on the GPU, on the whole batch:
a crop and a flip, a colour jitter, a normalisation and an erased box are one fused kernel launch per batch.
Everything that carries coordinates, such as masks, boxes, landmarks and flow, follows the geometry. Without a
GPU, the same stages run natively on the CPU with the same draws ([On the CPU](#on-the-cpu)).

```python
train = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    .transform(
        forebay.RandomResizedCrop(224),
        forebay.HFlip(),
        forebay.ColorJitter(0.4, 0.4, 0.4),
        forebay.Normalize(MEAN, STD),
        forebay.RandomErasing(0.25),
    )
)
val = (
    forebay.Pipeline(val_plan, forebay.Image())
    .transform(
        forebay.Resize(256),
        forebay.CenterCrop(224),
        forebay.Normalize(MEAN, STD),
    )
)
```

This page covers the batch transforms, the op catalogue, and the batch-level stages: Mixup and CutMix,
Mosaic, and heatmaps. It then explains the ordering and fusion rules, and why a batch is reproducible. The
transforms' parameters are in the [API reference](../reference/augment.md).

![Eight toy images through each stage](../assets/augment_grid.png)

The rows show, from top to bottom:

1. the decoded images;
2. `RandomScaleCrop` and `HFlip`, where the box, the mask and three corner points follow the image (the
   yellow box and the rings are the transformed annotations);
3. `RandomAffine`;
4. `ColorJitter` and `RandomGrayscale`;
5. `RandAugment`;
6. blur and noise;
7. `RandomErasing` and `Occlude`;
8. `Mixup` and `CutMix`;
9. `Mosaic`.

This snippet makes the image. It needs the toy data described below.

```python
--8<-- "snippets/augment_grid.py"
```

```text
original                 torch.uint8 (8, 3, 128, 128)
RandomScaleCrop HFlip    torch.uint8 (8, 3, 96, 96)
RandomAffine             torch.uint8 (8, 3, 128, 128)
ColorJitter Grayscale    torch.float32 (8, 3, 128, 128)
RandAugment              torch.float32 (8, 3, 128, 128)
Blur Noise               torch.float32 (8, 3, 128, 128)
RandomErasing Occlude    torch.float32 (8, 3, 128, 128)
Mixup / CutMix           torch.float32 (8, 3, 128, 128) target [0.0, 0.9733003377914429, 0.02669966220855713, 0.0]
Mosaic                   torch.uint8 (8, 3, 128, 128)
```

`docs/snippets/make_toy_shapes.py` makes the toy data in `data/shapes`: 64 coloured rectangles on a grid,
each with its box, three corner points, a class and a mask. A small [`.map`][forebay.Pipeline.map] stage
keyed by the dataset row attaches the annotation arrays to the batch, as the zoo's pipelines do
([Custom kernels and .map](kernels.md)).

## Geometric transforms and targets

The geometric ops transform every target column according to its **role** ([`forebay.Role`][forebay.Role]).
A chain of geometric ops only leaves dtypes alone, so a `uint8` image stays `uint8`, as torchvision's
geometric transforms do. With photometric ops in the chain, both run in one fused pass over the `uint8` image
column, which writes `float32` in `[0, 1]`, or in the `Normalize` range, or another output type such as
`torch.bfloat16`. Either way the geometric draws are the same, so the other targets follow the image.

| role | follows the geometry by |
|---|---|
| `IMAGE` | bilinear resample |
| `MASK` | nearest neighbour, so labels stay labels |
| `DEPTH` | bilinear resample, with values kept |
| `VECTOR_FIELD` | resampling; each component scales with the resize and negates on a flip (optical flow, normals) |
| `POINTS` / `POINTS_INDEX` | mapping the coordinates (continuous coordinates with pixel centres at +0.5, or integer pixel indices) |
| `BOXES` | mapping the four corners and taking the enclosing box |
| `INTRINSICS` | updating the `[B, 3, 3]` camera matrices to follow the image |
| `NONE` | nothing: labels, embeddings and text are untouched |

A target's role is declared on its source, as in
`forebay.Tensor("mask", role=forebay.Role.MASK, belongs_to="image")`, and a plain `image` column is an image. A
key that a `.map` stage adds is declared by that stage, with
`.map(fn, targets={"key": forebay.Target(forebay.Role..., belongs_to="image")})`. Each transform moves every
target declared before it. A column's kind says only how its bytes decode, never its role.

```python
--8<-- "snippets/augment_targets.py"
```

```text
geometric: torch.uint8 (8, 3, 96, 96) | augment: torch.float32 (8, 3, 96, 96)
mask torch.uint8 (8, 96, 96) boxes (8, 1, 4) points (8, 3, 2)
same draws: True True
0 box [4.2, 50.7, 86.3, 90.2] mask extent [4, 51, 86, 90]
1 box [8.1, 47.6, 69.5, 93.2] mask extent [8, 48, 69, 93]
2 box [14.0, 13.0, 70.0, 79.0] mask extent [14, 13, 70, 79]
```

Things to know:

- Points and boxes are **mapped, not clipped or dropped**. A box that leaves the crop keeps its mapped
  coordinates, which can fall outside the output. If the loss needs it, filter them in your own stage.
  The mask is resampled, so it is cut at the crop.
- `HFlip(pairs=...)` swaps landmark indices on a flip, so that the left and right eyes stay left and right.
  Without the pairs, points are mirrored but not re-indexed.
- All targets of a batch must have the same input size. Columns that are not images are transformed by their
  role and never by the photometric ops.
- Photometric ops touch only the augmented columns. The default is `image`, or `video` with a
  [`forebay.Video`][forebay.Video] source, with one draw per clip. You can augment several image columns, such
  as `("img1", "img2")`, and give `ColorJitter` an independent jitter per column, as RAFT does.
- The sizing transforms and an `HFlip` right after them run in the decoder. The targets follow them too, as
  described next.

### Targets through the sizing transforms

The sizing transforms and an `HFlip` right after them crop, resize and mirror the images inside the decoder,
before the batch exists. Forebay then applies each sample's crop box and flip to the other targets, as soon as
the batch is decoded and before any other stage: masks, depth and flow are resampled to the images' size, and
points, boxes and camera matrices are mapped. A mask read as an image column, with
[`forebay.Image("mask", role=forebay.Role.MASK, belongs_to="image")`][forebay.Image], is sized by the decoder itself with
nearest neighbour ([`Interpolation.NEAREST`][forebay.Interpolation]), so its labels are never blended, and it is
delivered as `(B, 1, H, W)` with the values its files store.

```python
--8<-- "snippets/augment_follow.py"
```

```text
image (8, 3, 96, 96) mask (8, 96, 96) labels [0, 1]
0      corner (  0.6,  59.8) mask extent [0, 59, 83, 96]
1      corner ( 52.7,  16.2) mask extent [52, 16, 96, 71]
2      corner (  5.5,  -3.0) mask extent [5, 0, 91, 77]
3 flip corner ( 96.5,  17.2) mask extent [60, 17, 96, 90]
```

- Declare the targets on their sources (`role=`, `belongs_to=`), so that they are known when the batch is
  decoded.
- A mask image column is sized with the image's crop only when both are stored at the same size; otherwise the
  pipeline raises at the first batch. Depth, flow and other non-mask targets are read with
  [`forebay.Tensor`][forebay.Tensor], since the image decoder delivers 8-bit RGB.
- A key that a `.map` stage adds is not moved: it is added after the crop. Such a stage can move source
  annotations itself with `batch["crop"]`, `batch["flip"]` and
  [`forebay.geometric.crop_points`][forebay.geometric.crop_points].
- Video clips and image clips are sized in their decoders without targets. Size them with a plain `Resize` and
  move every target with a geometric op later in the chain.

## The op catalogue

In the last column, "same" means that the op's docstring states that library's semantics. For the
torchvision ops, `forebay.augment.reference` is the per-op oracle, described below. "Closest" means a
comparable op in that library that was not compared parameter by parameter.

| op | what it does | same / closest |
|---|---|---|
| [`forebay.RandomScaleCrop`][forebay.RandomScaleCrop] | scales by `2^U(lo, hi)`, with an optional per-axis stretch, then crops at random to the output size | RAFT `FlowAugmentor` spatial transform; no torchvision equivalent (`RandomResizedCrop` runs in the image decoder) |
| [`forebay.HFlip`][forebay.HFlip], [`forebay.VFlip`][forebay.VFlip] | flips with probability `p`, and can re-index landmarks | torchvision `RandomHorizontalFlip` / `RandomVerticalFlip`; albumentations `HorizontalFlip` / `VerticalFlip` (closest) |
| [`forebay.RandomAffine`][forebay.RandomAffine] | rotates, translates, scales and shears about the centre; `forebay.Dist.NORMAL` draws from normals (STAR / RwSa alignment) | torchvision `RandomAffine` (same, uniform); albumentations `Affine` (closest) |
| [`forebay.RandAugment`][forebay.RandAugment] | applies `n` ops per image from timm's 15 increasing-severity ops, with PIL arithmetic and `uint8` between ops | timm `rand-m9-mstd0.5-inc1` (same, except bilinear only; timm picks bilinear or bicubic) |
| [`forebay.ColorJitter`][forebay.ColorJitter] | jitters brightness, contrast, saturation and hue in a random order per sample, optionally per column | torchvision `ColorJitter` (same, v2 functional arithmetic); albumentations `ColorJitter` (closest) |
| [`forebay.RandomGrayscale`][forebay.RandomGrayscale] | converts to grey and keeps three channels | torchvision `RandomGrayscale` (same); albumentations `ToGray` (closest) |
| [`forebay.RandomGamma`][forebay.RandomGamma] | computes `x ** gamma`, with gamma drawn from one or several ranges | torchvision `adjust_gamma` with a drawn gamma; albumentations `RandomGamma` (closest) |
| [`forebay.GaussianBlur`][forebay.GaussianBlur] | applies a separable Gaussian with reflect padding | torchvision `GaussianBlur` (same); albumentations `GaussianBlur` (closest) |
| [`forebay.BoxBlur`][forebay.BoxBlur] | applies a `k x k` mean filter, with `k = floor(U[lo, hi])` | OpenCV `cv2.blur` (same, reflect-101); albumentations `Blur` (closest) |
| [`forebay.RandomNoise`][forebay.RandomNoise] | blends in uniform noise or adds normal noise, clamped to `[0, 1]` | STAR / RwSa "noise fusion"; albumentations `GaussNoise` (closest, for `Dist.NORMAL`) |
| [`forebay.Normalize`][forebay.Normalize] | computes `(x - mean) / std` per channel, and can write BGR | torchvision `Normalize` (same) |
| [`forebay.RandomErasing`][forebay.RandomErasing] | fills one random box with a constant, a colour per box, or per-pixel noise | torchvision / timm `RandomErasing` (same; `EraseMode.CONST` / `RAND` / `PIXEL` are timm's `const` / `rand` / `pixel`) |
| [`forebay.Occlude`][forebay.Occlude] | fills a number of boxes with the mean colour or a constant, sized in pixels or relative to the image | RAFT's eraser, STAR / RwSa occlusion; albumentations `CoarseDropout` (closest) |
| [`forebay.Mixup`][forebay.Mixup] | mixes each image with its partner and writes soft targets (below) | timm `Mixup` (Mixup and CutMix) |
| [`forebay.Mosaic`][forebay.Mosaic] | places four images on a canvas, warps the perspective, applies HSV gains and a flip; boxes follow (below) | ultralytics `Mosaic` + `RandomPerspective` + `RandomHSV` + `RandomFlip` |
| [`forebay.Heatmaps`][forebay.Heatmaps] | renders Gaussian landmark heatmaps, optionally stretched along contours (below) | HRNet / STAR / RwSa heatmap encoder |

Some ops are not provided: torchvision's `AutoAugment`, `TrivialAugment` and `AugMix`, ultralytics' `MixUp`
and `CopyPaste`, elastic and optical distortions, and any 3D op. Write a transform that is not here as a
[custom kernel](kernels.md) or a [`.map`][forebay.Pipeline.map] function.

Correctness is checked against torchvision itself. `forebay.augment.reference` runs the same draws through
`torchvision.transforms.v2.functional`, op by op, and is the oracle that the fused path must match.

```python
--8<-- "snippets/augment_oracle.py"
```

```text
max |fused - torchvision| = 5.042552947998047e-05 on values up to 2.327763319015503
ValueError: augment: ops apply in the order geometric, RandAugment, ColorJitter, RandomGrayscale, RandomGamma, GaussianBlur / BoxBlur, RandomNoise, Normalize, RandomErasing, Occlude; pass them in that order
```

## RandAugment

`forebay.RandAugment(m=9, n=2, mstd=0.5)` is timm's `rand-m9-mstd0.5-inc1`. For each image, it chooses `n`
ops uniformly, with replacement, from timm's increasing-severity set, and applies each with probability `p`.
The magnitude is drawn from `N(m, mstd)` and clipped to `[0, mmax]`, and signed ops are negated half the
time.

RandAugment works on `uint8` images with PIL's arithmetic, and rounds each op's result to `uint8` as timm's PIL
pipeline does. It cannot be combined with the batch geometric ops (`RandomScaleCrop`, `HFlip`, `VFlip`,
`RandomAffine`) in one chain, and trying raises an error. Open the chain with `RandomResizedCrop` and `HFlip`,
which run in the decoder, as timm does: `transform(forebay.RandomResizedCrop(224), forebay.HFlip(),
forebay.RandAugment(), ...)`.

```python
pipe = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    # in the decoder
    .transform(
        forebay.RandomResizedCrop(224),
        forebay.HFlip(),
        forebay.RandAugment(m=9, mstd=0.5),
        forebay.Normalize(MEAN, STD),
        forebay.RandomErasing(0.25, mode=forebay.EraseMode.PIXEL),
    )
    .mixup(
        forebay.Mixup(
            mixup_alpha=0.8,
            cutmix_alpha=1.0,
            label_smoothing=0.1,
            num_classes=1000,
        )
    )
)
```

That is the zoo's `image_cls_timm` pipeline. On the repository's benchmark box (Ryzen 5 3600, RTX 2060
SUPER), with an ImageNet-500 subset and batch 256, it runs at 11,228 images/s, against 1,358/s for timm's
own loader with 12 workers. forebay's number is bound by JPEG decode on the CPU, not by augmentation
(`zoo/README.md`); `pipe.explain()` shows which.

## Mixup and CutMix

[`Pipeline.mixup`][forebay.Pipeline.mixup] mixes each image with its partner, `B - 1 - i`. It turns the
integer `label` column into **soft targets**, written to `batch["target"]` as `float32 [B, num_classes]`.
The images are mixed in place, and `label` is left as it was.

Use it after `.transform`, because it mixes normalised float images, and train with a loss that takes
probabilities, such as `F.cross_entropy(logits, batch["target"])`. The local batch size must be even.

The modes are timm's. `forebay.MixupMode.BATCH` makes one draw for the batch and mixes it with its flip,
while `PAIR` and `ELEM` make a draw per pair or per element. Mixup draws `lambda ~ Beta(mixup_alpha)`.
CutMix pastes a box, either from `rand_bbox` corrected to the clipped area or from `cutmix_minmax`. A switch
probability picks between Mixup and CutMix.

```python
--8<-- "snippets/augment_mixup.py"
```

```text
mixup, one lambda per batch
  label  [0, 1, 2, 3] -> target (8, 4) rows sum to [1.0, 1.0]
  sample 0: [0.777, 0.025, 0.025, 0.173]  partner (7): 3
cutmix, one box per pair
  label  [0, 1, 2, 3] -> target (8, 4) rows sum to [1.0, 1.0]
  sample 0: [0.695, 0.025, 0.025, 0.255]  partner (7): 3
```

Sample 0, of class 0, is mixed with its partner, of class 3. With label smoothing 0.1, the two other
classes keep `0.1 / 4 = 0.025`, so the first row reads `0.777 + 0.173 + 2 x 0.025 = 1`.

## Mosaic

[`Pipeline.mosaic`][forebay.Pipeline.mosaic] is ultralytics' training composition. Each output places its
own image and three partners **from the same batch** on a `2s x 2s` canvas filled with 114. The canvas is
warped back to `s x s` by `RandomPerspective`'s matrix (rotation, scale, shear and translation), followed by
HSV gains and a horizontal flip. Boxes follow, and ultralytics' `box_candidates` filters them. The input is
images letterboxed by `ResizeShortestEdge` plus your per-image boxes and classes:

```python
pipe = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    .transform(forebay.ResizeShortestEdge(640, max_size=640, divisibility=640))
    # batch["boxes"]: per image [n, 4] xyxy, batch["cls"]: [n]
    .map(
        attach_boxes,
        targets={
            "boxes": forebay.Target(forebay.Role.BOXES, belongs_to="image"),
            "cls": forebay.Target(belongs_to="boxes"),
        },
    )
    .mosaic(forebay.Mosaic(imgsz=640))
)
```

The stage finds its columns by role: the image's one `BOXES` follower, and that follower's first companion as
the classes. Further companions, such as areas or track ids, move with the boxes. The boxes can also come from
a source, `forebay.Tensor("boxes", role=forebay.Role.BOXES, belongs_to="image", pad=n)` with
`forebay.Tensor("cls", belongs_to="boxes", pad=n)`; read them padded, since the sizing transforms move followers of
shape `(B, n, ...)`.

`SHORT_EDGE` needs `width` and `height` columns in the dataset, which the toy data has. The last row of the
picture above is `Mosaic(imgsz=128)`.

The partners come from the batch, whereas ultralytics draws them from a buffer of recently loaded images.
The composition therefore depends on the batch ([Determinism](#determinism)). On the benchmark box, with
LVIS val2017 at `imgsz` 640, Mosaic, perspective, HSV and flip, and batch 16, it runs at 2,890 images/s,
against 416/s for ultralytics' `YOLODataset` with 4 workers. It is bound by JPEG decode on the CPU
(`zoo/README.md`).

## Heatmaps

[`Pipeline.heatmaps`][forebay.Pipeline.heatmaps] renders Gaussian landmark heatmaps from a points column
**after** the geometric ops, so the heatmap and the image agree. It draws the image's one points follower, in
the coordinates its role says: `Role.POINTS` continuous (pixel centres at +0.5), `Role.POINTS_INDEX` integer
pixel indices. It writes `float32 [B, K, H / stride,
W / stride]` to `batch["heatmap"]` in one GPU kernel. It can reproduce the integer-snapped windows of HRNet
and STAR exactly, and it can stretch points along face contours into a ridge.

```python
--8<-- "snippets/augment_heatmaps.py"
```

```text
heatmap torch.float32 (8, 3, 32, 32)  points (8, 3, 2)
peak - point, max over the batch (input pixels): 1.99
```

Here the heatmap peaks sit within 2 input pixels, half a heatmap cell, of the transformed points.

The `landmarks_rwsa` zoo entry runs the whole STAR / RwSa recipe on WFLW: a flip with the WFLW pairs, a
normal `RandomAffine`, grayscale, gamma, blur, noise, occlusion and 98 heatmaps. On the same benchmark box,
with batch 32 at 256x256, it runs at 10,362 samples/s, against 309/s for the reference loader.

## Ordering and fusion

The transforms run in **one fixed order**. Listing them out of order is an error (the message above), and each
kind may appear once:

0. the sizing transforms (`RandomResizedCrop`, `Resize`, `CenterCrop`, `ResizeShortestEdge`), with an
   `HFlip` right after them, all in the decoder
1. geometric ops (`RandomScaleCrop`, `HFlip` / `VFlip`, `RandomAffine`)
2. `RandAugment` (alone, never with geometric ops)
3. `ColorJitter`, `RandomGrayscale`, `RandomGamma`
4. `GaussianBlur` or `BoxBlur` (one of them)
5. `RandomNoise`, `Normalize`, `RandomErasing`
6. `Occlude`

The fixed order lets the geometric resample, the colour ops, `Normalize` and `RandomErasing` run as **one
Triton pass** over the batch, with each pixel kept in registers. The resample is bilinear, with no `uint8`
rounding between it and the colour ops, and no intermediate image is held in memory.

Two details of the pass:

- `ColorJitter`'s contrast blends with each image's mean grey after the ops before it. A first launch
  therefore computes per-block partial sums. It uses no atomics, so the result is bitwise reproducible.
- `GaussianBlur` needs neighbouring pixels. With it, the pass stops before `Normalize`, two separable blur
  passes follow, and a last pass normalises and erases.

`RandAugment` is a stage of its own, with PIL arithmetic op by op and `uint8` between ops. `Mixup`,
`Mosaic` and `Heatmaps` are separate stages that run in the order you call them, as in
`.transform(...).mixup(...)` or `.transform(...).heatmaps(...)`.

Every one of these stages (`.transform`, `.mixup`, `.mosaic`, `.heatmaps`, `.kernel` and
`.map`) is a map stage. The batch's kernels are launched on a side CUDA stream while the previous batch is
still in your training step, and your stream waits for them before the batch is handed over. The draws of
`.transform` are made in Rust with the GIL released, with one upload and the kernel launches per batch.
`pipe.explain()` ([Explain and check](../concepts/explain.md)) reports how much host time the map stages
take on the training loop's thread.

## Determinism

Every random number is a pure function of the sample's draw key (`batch["draw"]`: the plan seed and the sample's
use folded into one 64-bit key), the op, and a counter `k`, computed with splitmix64. It is made when the batch is built, and never comes from a global
RNG or a worker's RNG. A sample's augmentation therefore does not depend on its slot in the batch, the
thread count, the number of ranks, or whether the run was resumed:

```python
--8<-- "snippets/augment_determinism.py"
```

```text
same run twice:      True
resumed at step 3:   True
2 ranks == 1 rank:   True
another seed differs: True
```

Two stages depend on the batch's composition rather than on one sample. `Mosaic` takes its partners from
the local batch. `Mixup` in `BATCH` mode draws once per local batch, keyed by the draw key of the batch's first sample, as
timm's per-process random state does. Both are reproducible for the same plan, rank layout and batches, but
they change when you change the number of ranks. Per-sample ops do not change.

`forebay.augment.params(ops, draw_keys, H, W)` returns the draws themselves for any draw keys: the
crop box, the jitter factors, the erase box and so on. `params_reference` makes the same draws in NumPy. Use
them to log or test what a sample received. Custom kernels draw from the same generator through
`forebay.kernels.rand.uniform`, and your own Python code through `forebay.random.uniform`
([Custom kernels](kernels.md)).

## On the CPU

A pipeline that delivers to the CPU, through `to_numpy()`, `to_torch("cpu")` or no `to_*()` call, runs
`.transform` (RandAugment included), `.mixup`, `.mosaic` and `.heatmaps` in Rust on the CPU.
Each stage is one call per batch, with the images spread over the pipeline's stage threads. Each pixel goes
through vectorised loops, using AVX2 and FMA where the CPU has them. No Python runs per image, and PyTorch
is not needed. The functions behave the same on host arrays: `forebay.augment.fused(x)` with a NumPy array
or a CPU tensor returns one of the same kind.

Two settings size a CPU pipeline's work, and both default to all cores:

- `forebay.tuning.Loader` sets each source's decode threads, including the video decoders.
- `forebay.tuning.Stages` sets the size of the stages' worker pool. Each pipeline owns its own pool, so two
  pipelines in one process do not share workers. Direct calls of the functions outside a pipeline use one
  pool of all cores, shared by the process.

The sources decode the next batches while the stages run on this one, so the two pools run side by side.
`pipe.explain()` reports both.

The CPU stages make the same draws as the GPU stages, from the same function of draw key and op.
They also follow the same arithmetic step by step, including where the GPU kernels fuse a multiply and an
add. Against the GPU stage on the same batch, the results are:

| stage | CPU against GPU |
|---|---|
| geometric ops: uint8 images (bilinear), masks (nearest), points, boxes, intrinsics | identical |
| geometric ops: float targets (depth, float images; flow under `RandomAffine`) | identical; flow within float rounding (1e-7 relative) |
| RandAugment | identical, except pixels whose affine source point sits exactly on a rounding tie (a few in 10,000 at the largest shear) |
| `.mixup` (images and soft targets), `.mosaic` (images and boxes) | identical |
| `.transform`'s float ops, `.heatmaps` | within float rounding, because the GPU's division, exp, log and cos are not exactly rounded; the CPU is as close to the torchvision reference as the GPU is, or closer |

User kernels (`.kernel`) are Triton code and need a GPU. The throughputs below are for a batch of 64 on a
6-core Ryzen 5 3600 (12 threads):

| stage | CPU, 1 thread | CPU, 12 threads | RTX 2060 SUPER |
|---|---|---|---|
| `.transform` 256² → 224² float32 (crop, flip, ColorJitter, grayscale, Normalize, erasing) | 1,560 img/s | 9,100 img/s | 56,000 img/s |
| the same + `GaussianBlur(23)` (p = 0.5) | 970 | 5,900 | 31,500 |
| RandAugment (n = 2) + Normalize, 224² | 1,800 | 9,800 | 44,000 |
| geometric ops, uint8 256² → 224² (crop, flip) | 1,120 | 5,700 | 55,000 |
| geometric ops, uint8 256², `RandomAffine` | 410 | 2,800 | 35,600 |
| `.mixup` float32 224² | 11,300 | 11,400 (memory bound) | 55,000 |
| `.mosaic` 640 (+ perspective, HSV) | 49 | 380 | 15,400 |
| `.heatmaps`, 17 points, 256 → 64 | 32,000 | 117,000 | 108,000 |

## Boxes of volumes (3D)

For volumes, boxes are the plan's units, not an augmentation: `Plan(units=forebay.Boxes(size, per_row=n,
center=...))` samples boxes the way MONAI's `RandCropByPosNegLabeld` does. With
`center=forebay.Foreground("label", fraction=f)`, a share `f` of the boxes is centred on a foreground voxel and
the rest on a background voxel, then shifted to lie inside the volume (`fraction=0.5` is MONAI's
`pos=1, neg=1`). `center=forebay.ByClass("label", weights=...)` picks the centre's class from per-class weights,
as `RandCropByLabelClasses` does, and the default, `forebay.Anywhere()`, centres boxes on uniform random voxels.
The volumes are `forebay.Tensor` sources: `forebay.Tensor("image", role=forebay.Role.IMAGE)` and
`forebay.Tensor("label", role=forebay.Role.MASK, belongs_to="image")`, both cut by the same box.

The centres are drawn **when planning**, so `plan.view()` lists every box, with its row, class, centre
and start, before a byte is read. A box reads only the chunks it touches. Volumes come from
`forebay.tools.ingest_volumes`, and `docs/snippets/make_toy_volumes.py` makes six small ones.

```python
--8<-- "snippets/augment_patches.py"
```

```text
planned: {'row': [5, 4, 5, 2], 'class': [0, 1, 1, 0], 'center_d': [16, 23, 49, 41], 'start_d': [0, 7, 32, 25]}
image torch.float32 (4, 1, 32, 32, 32)  label torch.uint8 (4, 1, 32, 32, 32)
class [0, 1, 1, 0]  foreground share 0.00 0.13 0.25 0.04
```

An intensity range, `forebay.Tensor("image", intensity=(a_min, a_max, b_min, b_max))`, applies MONAI's
`ScaleIntensityRange` and makes the image `float32`. Without it, the stored dtype is kept.
`Plan(window=forebay.StorageWindow(reuse=n))` reads a volume whole once and serves all its `n` boxes from it.

The zoo's `medical_monai` entry trains on MSD spleen with four `96^3` boxes per volume and batch 8. As
ingested, it runs at 1,227 boxes/s on a Ryzen 5 3600 with an RTX 2060 SUPER and 32 GB, against
33/s for MONAI's `CacheDataset` with 4 workers. With nvCOMP, `forebay.Tensor(decompress=forebay.Decompress.GPU)`
decompresses a batch's chunks in one call.

There are **no 3D augmentation ops**. The ops above take 2D images and video clips (`[B, T, 3, H, W]`), not
`[B, C, D, H, W]`. Put flips, rotations and intensity shifts of boxes in a
[`.map`][forebay.Pipeline.map] stage or a [custom kernel](kernels.md).
