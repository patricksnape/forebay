# Transforms

When you crop a photo for classification, the class label stays the same. When you crop it
for object detection, the bounding boxes have to move with the objects. Forebay uses each
column's [role](#geometric-transforms-and-targets) to decide how to transform it.

Follow a rectangle down one column of the grid. Each row starts from the original images at
the top. In the second row, the yellow box and the three coloured rings mark where the box
and corner points ended up after a random crop and flip.

![Eight rectangles before and after cropping, flipping, colour changes and mixing](../assets/augment_grid.png)

The grid lines make the effect of `RandomAffine` easy to see. Compare that row with
`ColorJitter` and `RandomGrayscale`, which change the colours while leaving the grid in place.
The last two rows combine images from the batch using [Mixup and CutMix](#mixup-and-cutmix)
and [Mosaic](#mosaic).

<details markdown="1">
<summary>Generate the rectangles for the examples</summary>

Run this once to create `data/shapes`. Each of the 64 images has a bounding box, three
corner points, a class label and a mask. You need NumPy and Pillow for the setup, and
PyTorch and a CUDA GPU for the examples below.

```python
--8<-- "snippets/make_toy_shapes.py"
```

</details>

<details markdown="1">
<summary>Reproduce the grid</summary>

After creating `data/shapes`, run this script to save `data/augment_grid.png`. A
[`.map` stage](kernels.md) uses the dataset row to look up each image's annotations.

```python
--8<-- "snippets/augment_grid.py"
```

```text
original                 torch.uint8 (8, 3, 128, 128)
RandomScale RandomCrop   torch.uint8 (8, 3, 96, 96)
RandomAffine             torch.uint8 (8, 3, 128, 128)
ColorJitter Grayscale    torch.uint8 (8, 3, 128, 128)
RandAugment              torch.uint8 (8, 3, 128, 128)
Blur Noise               torch.uint8 (8, 3, 128, 128)
RandomErasing Occlude    torch.uint8 (8, 3, 128, 128)
Mixup / CutMix           torch.float32 (8, 3, 128, 128) target [0.0, 0.9733003377914429, 0.02669966220855713, 0.0]
Mosaic                   torch.uint8 (8, 3, 128, 128)
```

</details>

## Choose transforms for training and validation

Pass transforms to [`Pipeline.transform`][forebay.Pipeline.transform] in the order you want
to apply them. Start with [sizing and cropping](images.md#sizing-and-cropping) so the decoder
can crop the image as it reads it.

For example, these two pipelines use the `plan` and `val_plan` for your training and validation
sets. Both produce 224 × 224 images with the same normalisation. The training pipeline varies
the crop, orientation and colours. Validation always takes the centre crop.

```python
train = forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label")).transform(
    forebay.RandomResizedCrop(224),
    forebay.HFlip(),
    forebay.ColorJitter(0.4, 0.4, 0.4),
    forebay.Normalize(),
    forebay.RandomErasing(0.25),
)
val = forebay.Pipeline(val_plan, forebay.Image(), forebay.Fields("label")).transform(
    forebay.Resize(256),
    forebay.CenterCrop(224),
    forebay.Normalize(),
)
```

See the [API reference](../reference/augment.md) for parameters, [Ordering and fusion](#ordering-and-fusion)
for how Forebay combines operations and [On the CPU](#on-the-cpu) for runs without a GPU.

## Geometric transforms and targets

A segmentation mask and a colour image can both be PNG files. When you resize the image,
you can blend neighbouring pixels. Blending two class IDs in a mask could invent a third class.
Set `role=forebay.Role.MASK` to use the nearest label and `belongs_to="image"` to share the
image's crop and flip.

The file format tells Forebay how to decode a column. Its [`Role`][forebay.Role] tells Forebay
how to move the values when an image changes shape or orientation.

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

Declare each target on its source or, if a [`.map` stage](kernels.md) adds it, in the
stage's `targets` argument. A transform acts on the targets declared before it.

Run the rectangle setup above, then compare two pipelines. The first changes only the geometry.
The second also changes colours. Do the masks and boxes still line up?

```python
--8<-- "snippets/augment_targets.py"
```

```text
geometric: torch.uint8 (8, 3, 96, 96) | augment: torch.uint8 (8, 3, 96, 96)
mask torch.uint8 (8, 96, 96) boxes (8, 1, 4) points (8, 3, 2)
same draws: True True
0 box [4.0, 50.3, 85.0, 90.7] mask extent [4, 50, 85, 91]
1 box [5.9, 48.0, 69.4, 94.0] mask extent [6, 48, 69, 94]
2 box [12.4, 10.5, 71.5, 82.2] mask extent [12, 10, 71, 82]
```

Look at sample 0. The box starts at `(4.2, 50.7)` and the first mask pixels start at `(4, 51)`.
The coordinates agree to the nearest pixel. Both pipelines keep the image `uint8` (since there
is no `Normalize` or explicit `dtype=`), and the two `True` values show that both pipelines
used the same geometry.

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

### Targets through the sizing transforms

For a crop that runs in the decoder, declare the targets on their sources.
The decoder applies the same crop and flip to the image and the mask, using
[nearest-neighbour interpolation][forebay.Interpolation] for the mask. Forebay maps the
corner points as soon as the batch is decoded.

The mask arrives with shape `(B, 1, H, W)`. Select channel 0 to compare the visible part of
each rectangle with the coordinates of its top-left corner.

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

In sample 2 the corner has `y = -3.0`. It lies above the crop, while the visible mask
starts at `y = 0`. The mask still contains only the original labels, 0 and 1.
In sample 3 the flip moves the original top-left corner to the right.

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
| [`forebay.RandomScale`][forebay.RandomScale] | scales by a random factor, with an optional stretch of each axis; a `RandomCrop` follows it, in the same resample | RAFT `FlowAugmentor` spatial transform; torchvision `RandomResizedCrop` runs in the image decoder |
| [`forebay.RandomCrop`][forebay.RandomCrop] | crops at a random position | torchvision `RandomCrop` (closest: no padding) |
| [`forebay.HFlip`][forebay.HFlip], [`forebay.VFlip`][forebay.VFlip] | flips with probability `p`, and can re-index landmarks | torchvision `RandomHorizontalFlip` / `RandomVerticalFlip`; albumentations `HorizontalFlip` / `VerticalFlip` (closest) |
| [`forebay.RandomAffine`][forebay.RandomAffine] | rotates, translates, scales and shears about the centre; `forebay.Dist.NORMAL` draws from normals (STAR / RwSa alignment) | torchvision `RandomAffine` (same, uniform); albumentations `Affine` (closest) |
| [`forebay.RandAugment`][forebay.RandAugment] | applies `n` ops per image from timm's 15 increasing-severity ops, with PIL arithmetic and `uint8` between ops | timm `rand-m9-mstd0.5-inc1` (same, except bilinear only; timm picks bilinear or bicubic) |
| [`forebay.ColorJitter`][forebay.ColorJitter] | jitters brightness, contrast, saturation and hue in a random order per sample, optionally per column or for all rows of a sample | torchvision `ColorJitter` (same, v2 functional arithmetic); albumentations `ColorJitter` (closest) |
| [`forebay.RandomGrayscale`][forebay.RandomGrayscale] | converts to grey and keeps three channels | torchvision `RandomGrayscale` (same); albumentations `ToGray` (closest) |
| [`forebay.RandomGamma`][forebay.RandomGamma] | computes `x ** gamma`, with gamma drawn from one or several ranges | torchvision `adjust_gamma` with a drawn gamma; albumentations `RandomGamma` (closest) |
| [`forebay.GaussianBlur`][forebay.GaussianBlur] | applies a separable Gaussian with reflect padding | torchvision `GaussianBlur` (same); albumentations `GaussianBlur` (closest) |
| [`forebay.BoxBlur`][forebay.BoxBlur] | applies a `k x k` mean filter, with `k = floor(U[lo, hi])` | OpenCV `cv2.blur` (same, reflect-101); albumentations `Blur` (closest) |
| [`forebay.RandomSolarize`][forebay.RandomSolarize] | inverts the values from a threshold up, with probability `p` | torchvision `RandomSolarize` (same, without rounding to `uint8` before it); albumentations `Solarize` (closest) |
| [`forebay.RandomNoise`][forebay.RandomNoise] | blends in uniform noise or adds normal noise, clamped to `[0, 1]` | STAR / RwSa "noise fusion"; albumentations `GaussNoise` (closest, for `Dist.NORMAL`) |
| [`forebay.Grayscale`][forebay.Grayscale] | converts to one grey channel, after the colour and noise ops | torchvision `Grayscale` (same) |
| [`forebay.Normalize`][forebay.Normalize] | computes `(x - mean) / std` per channel, and can write BGR | torchvision `Normalize` (same) |
| [`forebay.RandomErasing`][forebay.RandomErasing] | fills one random box with a constant, a colour per box, or per-pixel noise | torchvision / timm `RandomErasing` (same; `EraseMode.CONST` / `RAND` / `PIXEL` are timm's `const` / `rand` / `pixel`) |
| [`forebay.Occlude`][forebay.Occlude] | fills a number of boxes with the mean colour or a constant, sized in pixels or relative to the image | RAFT's eraser, STAR / RwSa occlusion; albumentations `CoarseDropout` (closest) |
| [`forebay.Mixup`][forebay.Mixup] | mixes each image with its partner and writes soft targets (below) | timm `Mixup` (Mixup and CutMix) |
| [`forebay.Mosaic`][forebay.Mosaic] | places four images on a canvas, warps the perspective, applies HSV gains and a flip; boxes follow (below) | ultralytics `Mosaic` + `RandomPerspective` + `RandomHSV` + `RandomFlip` |
| [`forebay.Heatmaps`][forebay.Heatmaps] | renders Gaussian landmark heatmaps, optionally stretched along contours (below) | HRNet / STAR / RwSa heatmap encoder |
| [`forebay.BlockMasks`][forebay.BlockMasks] | masks blocks of each image's patches (below) | BEiT / iBOT / DINOv2 block masking |

Some ops are not provided: torchvision's `AutoAugment`, `TrivialAugment` and `AugMix`, ultralytics' `MixUp`
and `CopyPaste`, elastic and optical distortions, and any 3D op. Write a transform that is not here as a
[custom kernel](kernels.md) or a [`.map`][forebay.Pipeline.map] function.

Correctness is checked against torchvision itself. `forebay.augment.reference` runs the same draws through
`torchvision.transforms.v2.functional`, op by op, and is the oracle that the fused path must match.

```python
--8<-- "snippets/augment_oracle.py"
```

```text
max |fused - torchvision| = 4.7633424401283264e-05 on values up to 2.1933014392852783
ValueError: augment: ops apply in the order geometric, RandAugment, ColorJitter, RandomGrayscale, RandomGamma, GaussianBlur / BoxBlur, RandomSolarize, RandomNoise, Grayscale, Normalize, RandomErasing, Occlude; pass them in that order
```

## RandAugment

`forebay.RandAugment(m=9, n=2, mstd=0.5)` is timm's `rand-m9-mstd0.5-inc1`. For each image, it chooses `n`
ops uniformly, with replacement, from timm's increasing-severity set, and applies each with probability `p`.
The magnitude is drawn from `N(m, mstd)` and clipped to `[0, mmax]`, and signed ops are negated half the
time.

RandAugment works on `uint8` images with PIL's arithmetic, and rounds each op's result to `uint8` as timm's PIL
pipeline does. Rotations, shears and translations are within one level of PIL's in under 1% of the pixels, and equal
elsewhere. It cannot be combined with the batch geometric ops (`RandomScale`, `RandomCrop`, `HFlip`, `VFlip`,
`RandomAffine`) in one chain, and trying raises an error. Open the chain with `RandomResizedCrop` and `HFlip`,
which run in the decoder, as timm does: `transform(forebay.RandomResizedCrop(224), forebay.HFlip(),
forebay.RandAugment(), ...)`.

Boxes, masks, points and other [targets](#geometric-transforms-and-targets) follow its rotations, shears and
translations. A translation can move an object out of the image, where its box keeps its mapped coordinates, so
filter such boxes if the loss needs it.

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
own loader with 12 workers. Forebay's number is bound by JPEG decode on the CPU, not by augmentation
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

The labels must run from 0 to `num_classes - 1`. The loop raises an error for a dataset whose labels do not, and
[`pipe.check()`](../concepts/explain.md#check) finds it before training. An image with boxes, a mask or other targets
raises an error too, since mixing two images leaves no single target that fits.

## Mosaic

[`Pipeline.mosaic`][forebay.Pipeline.mosaic] is ultralytics' training composition. Each output places its
own image and three partners **from the same batch** on a `2s x 2s` canvas filled with 114. The canvas is
warped back to `s x s` by `RandomPerspective`'s matrix (rotation, scale, shear and translation), followed by
HSV gains and a horizontal flip. Boxes follow, and ultralytics' `box_candidates` filters them. The input is
images letterboxed by `ResizeShortestEdge` plus your per-image boxes and classes:

```python
pipe = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    .transform(forebay.ResizeShortestEdge(640, max_size=640), forebay.Pad(multiple_of=640))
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

A mosaic moves boxes only. An image that also has a mask, points or another target raises an error, because
that target would no longer fit the image.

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

## Block masks

Masked image modelling hides part of an image and trains the model to predict it.
[`Pipeline.block_masks`][forebay.Pipeline.block_masks] draws the masks as BEiT, iBOT and DINOv2 do: it adds
rectangles of patches at random until they cover a share of the image, which is itself drawn per image.

```python
pipe = pipe.block_masks(forebay.BlockMasks((14, 14), ratio=(0.1, 0.5), p=0.5))
```

The grid is the image's size over the model's patch size, 224 / 16 here. `batch["image_mask"]` is a bool array
`(B, 196)`, True for a masked patch, on the output device. `batch["image_mask_count"]` holds the number of masked patches per
sample in host memory, so you can size a buffer for them without waiting for the GPU. About half of the images are masked with
`p=0.5`. Name the images with `columns=` when the pipeline reads
[several](images.md#several-crops-of-one-image); those with different random groups get independent masks.

DINOv2's own loader spreads the masking ratios evenly over each batch and masks an exact number of its crops. Forebay draws
both per image, so that a sample's mask does not depend on the rest of its batch.

## Ordering and fusion

The transforms run in **one fixed order**. Listing them out of order is an error (the message above), and each
kind may appear once:

0. the sizing transforms (`RandomResizedCrop`, `Resize`, `CenterCrop`, `ResizeShortestEdge`), with an
   `HFlip` right after them, all in the decoder
1. geometric ops (`RandomScale`, `HFlip` / `VFlip`, `RandomCrop`, `RandomAffine`)
2. `RandAugment` (alone, never with geometric ops)
3. `ColorJitter`, `RandomGrayscale`, `RandomGamma`
4. `GaussianBlur` or `BoxBlur` (one of them)
5. `RandomSolarize`, `RandomNoise`, `Grayscale`, `Normalize`, `RandomErasing`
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
`Mosaic`, `Heatmaps` and `BlockMasks` are separate stages that run in the order you call them, as in
`.transform(...).mixup(...)` or `.transform(...).heatmaps(...)`.

Every one of these stages (`.transform`, `.mixup`, `.mosaic`, `.heatmaps`, `.block_masks`, `.kernel` and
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
`.transform` (RandAugment included), `.mixup`, `.mosaic`, `.heatmaps` and `.block_masks` in Rust on the CPU.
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
| `.mixup` (images and soft targets), `.mosaic` (images and boxes), `.block_masks` | identical |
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

## Patches of volumes (3D)

For volumes, patches are the plan's units, not an augmentation: `Plan(units=forebay.Patches(size, per_row=n,
at=...))` samples them the way MONAI's `RandCropByPosNegLabeld` does. With
`at=forebay.Foreground("label", fraction=f)`, a share `f` of the patches is centred on a foreground voxel and
the rest on a background voxel, then shifted to lie inside the volume (`fraction=0.5` is MONAI's
`pos=1, neg=1`). `at=forebay.ByClass("label", weights=...)` picks the centre's class from per-class weights,
as `RandCropByLabelClasses` does, and the default, `forebay.Anywhere()`, centres patches on uniform random voxels.
The volumes are `forebay.Tensor` sources: `forebay.Tensor("image", role=forebay.Role.IMAGE)` and
`forebay.Tensor("label", role=forebay.Role.MASK, belongs_to="image")`, both cut by the same patch.
[Patches of 2D images](images.md#patches-of-an-image) use the same unit.

The centres are drawn **when planning**, so `plan.view()` lists every patch, with its row, class, centre
and start, before a byte is read. A patch reads only the chunks it touches. Volumes come from
`forebay.ingest.volumes`, and `docs/snippets/make_toy_volumes.py` makes six small ones.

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
`Plan(shuffle=forebay.StorageWindow(reuse=n))` reads a volume whole once and serves all its `n` patches from it.

The zoo's `medical_monai` entry trains on MSD spleen with four `96^3` patches per volume and batch 8. As
ingested, it runs at 1,227 patches/s on a Ryzen 5 3600 with an RTX 2060 SUPER and 32 GB, against
33/s for MONAI's `CacheDataset` with 4 workers. With nvCOMP, `forebay.Tensor(decompress=forebay.On.GPU)`
decompresses a batch's chunks in one call.

There are **no 3D augmentation ops**. The ops above take 2D images and video clips (`[B, T, 3, H, W]`), not
`[B, C, D, H, W]`. Put flips, rotations and intensity shifts of patches in a
[`.map`][forebay.Pipeline.map] stage or a [custom kernel](kernels.md).
