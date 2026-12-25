# Images

Images in a batch need the same height and width. If your photos come in different sizes,
decide which parts of each photo the model needs to see. A random crop gives a classifier a
different view each epoch. For a task where the whole scene matters, you can fit the image
inside a fixed frame and pad the edges.

[`forebay.Image`][forebay.Image] decodes the files. By default, `batch["image"]` contains
`uint8` pixels with shape `(batch, 3, height, width)`. Put resizing and cropping first in
[`.transform()`](augment.md) so the decoder can work on the region you keep. Add `Normalize`
to produce floating-point inputs for the model.

## Sizing and cropping

| What you need | Transforms to try |
|---|---|
| A different view for each training sample | `RandomResizedCrop(size)` followed by `HFlip()` |
| A repeatable view for validation | `Resize(n)` to set the short side, then `CenterCrop(size)` |
| A frame filled without stretching | `Resize((h, w), fit=forebay.Fit.COVER)` crops the excess at the centre. |
| The entire image at its original aspect ratio | `Resize((h, w), fit=forebay.Fit.CONTAIN)` pads the edges with black. |
| The entire image stretched to a fixed size | `Resize((h, w))` |
| A batch of images for [object detection](#detection-canvases) | `ResizeShortestEdge(sizes, max_size)` caps the long side and pads the batch; `Pad(multiple_of=32)` rounds the padded size up. |

### Compare five ways to resize a photo

Use the JPEGs from [Read your first batch](../getting-started/first-pipeline.md). The examples
need Pillow, PyTorch and a CUDA GPU. Run this setup once to create `data/sized`. It records the
image dimensions and adds two columns for the [image pairs](#several-image-columns) example.

```python
--8<-- "snippets/make_toy_sized.py"
```

The first image is 312 pixels wide and 364 pixels tall. Each pipeline below produces a batch
of eight images, each 128 pixels wide and 96 pixels tall. Compare `batch["crop"]` to see which
part of the original survives. Each box gives `(x, y, width, height)` in source pixels.

```python
--8<-- "snippets/images_crops.py"
```

```text
source of item 0: 312 x 364
RandomResizedCrop  (8, 3, 96, 128)    torch.uint8  source box of item 0: [54, 32, 194, 180]
Resize, CenterCrop (8, 3, 96, 128)    torch.uint8  source box of item 0: [19, 79, 274, 205]
Resize COVER       (8, 3, 96, 128)    torch.uint8  source box of item 0: [0, 64, 312, 235]
Resize             (8, 3, 96, 128)    torch.uint8  source box of item 0: [0, 0, 312, 364]
Resize CONTAIN     (8, 3, 96, 128)    torch.uint8  source box of item 0: [-87, 0, 485, 364]
```

`COVER` keeps a strip 235 pixels high, starting 64 pixels from the top. `CONTAIN` keeps the
entire photo. Its box starts at `x = -87` because it extends beyond the left edge. The extra
space on both sides becomes black padding.

`batch["flip"]` tells you whether Forebay mirrored each crop. [Masks and points](augment.md#targets-through-the-sizing-transforms)
follow the same crop and flip. If an image fails to decode, its crop box contains NaNs.

### Choose the crop parameters

- `RandomResizedCrop` draws the crop's area from the range `(0.08, 1.0)` and its aspect ratio from
  `(3/4, 4/3)` by default, as torchvision does. `image_cls_timm` uses the defaults. `clip_wds` narrows the
  area range to `(0.9, 1.0)`, as open_clip does.
- `Resize(n)` resizes the short side and keeps the aspect ratio, as torchvision's `Resize(n)` does, so the
  images still differ in shape and a `CenterCrop` follows. `Resize((h, w))` before the crop stretches the
  image to that size instead. Forebay centres the crop exactly, while torchvision rounds the resized size and
  the crop offset to whole pixels, so the two can sit up to half an output pixel apart. `clip_wds` evaluates
  with `Resize(224), CenterCrop(224)`.
- `fit=Fit.COVER` is the aspect-bucket resize and trim of kohya's sd-scripts (see [buckets](#aspect-buckets)).
- `Resize((h, w))` alone does not crop, so a later stage can crop the whole image jointly with other columns
  (see [pairs](#several-image-columns)). With `fit=Fit.CONTAIN` it letterboxes, as FFmpeg's
  `scale ... decrease` followed by `pad` does, which SPDL's `load_image_batch` uses. With aspect buckets,
  `Resize(None)` fits each image to its bucket.
- `ResizeShortestEdge` is described under [detection](#detection-canvases).
- Source pixels just past a crop's edge take part in the resize, as with PIL's `resize(box=)`, so a crop is the
  same region of the resized image. torchvision's `RandomResizedCrop` crops first, so its outermost pixels differ.
- A `CenterCrop` alone keeps the centre of images stored at one size, without resizing them.
- A `CenterCrop` larger than the image, or than the resized image, adds black borders, as torchvision's does.

If you omit the sizing transform, Forebay checks the recorded dimensions when you build the
pipeline. All images must have the same stored size. [`forebay.index.files`](ingest.md#files-and-folders)
records dimensions for local JPEG, PNG, AVIF, WebP, TIFF and JPEG 2000 files. For other inputs,
supply `width` and `height` through [a table](ingest.md#a-table-of-files-and-byte-ranges),
a Lance ingest or [annotations](annotations.md).

Keep sizing before other transforms. For example, putting `Resize` after `RandomAffine` raises
an error when you build the pipeline. The plan's seed and each sample's position determine
the random crop and flip, so [restarting a run](../concepts/model.md#exact-resume) reproduces them.

## Decoding and resizing

You choose where decoding and resizing happen. The choice costs or saves time, and it changes pixels by a
small amount. `jpeg=`, `jpeg2000=`, `tiff=` and `resize_on=` take a member of [`forebay.On`][forebay.On].

| Option | Values | Meaning |
|---|---|---|
| `jpeg=` | `CPU` (default) | the decode threads decode only the crop's region with libjpeg-turbo, DCT-scaled toward the output size |
| | `GPU` | nvJPEG: the GPU runs the IDCT and colour conversion, of only the crop's region with `RandomResizedCrop` and of the whole image otherwise. The decode threads run the Huffman decode, and the GPU runs it too for images above `forebay.tuning.Image(gpu_huffman_px=)` (default 1,000,000 pixels). CMYK images, and images nvJPEG cannot decode, fall back to the CPU |
| | `HARDWARE` | a fixed share of the items (`jpeg_share`, chosen by a hash of their stream position) goes to batched nvJPEG workers, which use the JPEG engine on A100, A30, H100 and L4-class GPUs and nvJPEG's GPU-hybrid decode elsewhere; the rest decode on the CPU as with `CPU`. Progressive, 4:1:0, 4:1:1 and 12-bit JPEGs go to the CPU |
| `jpeg2000=` | `CPU` (default) | the decode threads decode each JPEG 2000 image whole with openjp2 |
| | `GPU` | nvJPEG2000 (in the `forebay[cu12]` and `forebay[cu13]` extras): the decode threads parse each image and the GPU decodes it, only a random resized crop's region, straight into the source's [pixels](#bit-depth-and-channels). Images it cannot write in those pixels (another channel count or depth, subsampled or signed components) are decoded on the CPU |
| `tiff=` | `CPU` (default) | the decode threads decode each TIFF image whole |
| | `GPU` | nvTIFF (in the `forebay[cu12]` and `forebay[cu13]` extras) for LZW, deflate, PackBits and uncompressed images, with the same region decode and fallback as `jpeg2000=forebay.On.GPU` |
| `resize_on=` | `AUTO` (default) | `GPU` on a CUDA device, `CPU` when the pipeline runs on the CPU |
| | `GPU` | the decode threads decode only the crop, and a kernel resizes it on the source's stream |
| | `CPU` | the decode threads also resize, flip and lay out the image, and the GPU receives a copy (on the CPU path there is no copy). Every sizing chain works: letterbox bars and `ResizeShortestEdge` canvases are black where the box leaves the image, with its edge pixels weighted as the GPU kernel weighs them, and clip boxes past the frame repeat its edge |
| `dct_scaling=` | `True` (default) | the CPU decode uses 1/2 to 1/8 IDCT scaling when the crop is much larger than the output |
| `interpolation=` of the sizing transform ([`forebay.Interpolation`][forebay.Interpolation]) | `BILINEAR` (default) | PIL and torchvision antialiased bilinear |
| | `BICUBIC` | PIL and torchvision antialiased bicubic, the default of open_clip and torchvision |
| | `LANCZOS` | PIL's antialiased Lanczos, as SmolVLM and Idefics3 resize |
| | `AREA` | OpenCV's `INTER_AREA`: each output pixel averages the source pixels under it, weighted by overlap. It is how `forebay.prime` downscales, and the downscale of albumentations and many OpenCV pipelines |

The `GPU` and `HARDWARE` JPEG decoders need `resize_on=forebay.On.GPU` and libnvjpeg, which comes with
the CUDA toolkit or from `pip install nvidia-nvjpeg`. The hardware share is part of the data spec, not
a tuned knob, because it decides which decoder an image always gets and so its pixels (within IDCT
rounding). [`forebay.tune`][forebay.tune] sweeps the hardware decoder's batch size and worker count in
`forebay.tuning.Image(hw_jpeg_batch=, hw_jpeg_workers=)`, but never the share. With `GPU`, it sweeps
`gpu_huffman_px`, which moves work between the CPU and the GPU without changing any pixel: the Huffman decode
is lossless on both. `pipe.explain()` reports how busy each side is.

The example compares every variant against the defaults on one batch:

```python
--8<-- "snippets/images_decoders.py"
```

```text
variant                    max |diff|  mean |diff|   (levels of 255, against the defaults)
jpeg=GPU (nvJPEG)                   2        0.286
jpeg=HARDWARE, share 0.5            2        0.180
resize_on=CPU                       1        0.001
dct_scaling=False                   2        0.283
BICUBIC                             2        0.136
AREA                                1        0.158
```

The toy images are smooth gradients, so this table shows decoder rounding rather than the real difference
between them. In 64 COCO photos resized to 224 x 224 with the default settings, resizing on the CPU and on the
GPU gave the same pixels to within 1 level. Random `BICUBIC` crops, and either filter on synthetic noise and stripes,
reach 2 levels in up to 3 samples in a million. With `BILINEAR`, both differed from PIL by 0.5 levels on
average and by at most 43, and 3.4% of the samples were more than 3 levels apart.

DCT scaling is the main cause of that difference: libjpeg-turbo shrinks a large JPEG while decoding it, and PIL decodes
it whole. To match a model trained with PIL's resize, turn it off with `forebay.Image(dct_scaling=False)`. On the same
photos `BILINEAR` then stayed within 1 level of PIL on both devices, and within 2 with nvJPEG, which never scales while
decoding. `BICUBIC` stayed within 1 level in all but about 0.01% of the samples, and those differed by up to 9.

Video frames are resized by another filter, [plain bilinear sampling](video.md), on both devices.

EXIF orientation is not applied, as in PIL: rotate such images before you index them.

Which option to pick is a matter of measurement, not a rule. The zoo's baseline is the default: CPU
decode with GPU resize. Decoding is then CPU bound with as many threads as cores, and
[`forebay.tune`][forebay.tune] sets the thread count for the machine. On the benchmark machine, an RTX 2060
SUPER with no hardware JPEG engine, per-image nvJPEG was slower than the CPU. The lever there is the
hardware engine on A100 and H100 class GPUs, which is not measured here
([Performance](../performance/index.md)). `pipe.explain()` says whether the decode threads or the GPU are
the bottleneck.

## Formats

The format of each encoded image is detected per image. The default, `forebay.ImageFormat.AUTO`, accepts
JPEG, PNG, AVIF, WebP, TIFF and JPEG 2000 in any mix within a column. Every format but JPEG is decoded whole on
the decode threads, and the crop and resize run after it, on the GPU or on the CPU as for JPEG; `ava256` reads
its camera AVIFs through `forebay.Image`. TIFF files give their first image, and JPEG 2000 comes as a JP2 file or a
raw codestream. By default, as with PNG, the image arrives as 8-bit RGB: 16-bit samples keep their high byte,
alpha is dropped and grey is repeated in each channel; [Bit depth and channels](#bit-depth-and-channels) keeps
them. `ImageFormat.FBZC` is for columns of FBZC blobs written with
[`forebay.writer.encode_blob`][forebay.writer.encode_blob]. FBZC is lossless like PNG, and it is decompressed in chunks
on the GPU with nvCOMP, so PCIe carries compressed bytes. The default decompression,
`decompress=forebay.On.AUTO`, uses nvCOMP when `nvidia-libnvcomp-cu13` or `-cu12` is installed, and the CPU
otherwise. FBZC is the only format you have to name.

```python
--8<-- "snippets/images_lossless.py"
```

```text
{'fbzc': 'fbzc', 'png': 'png'}
fbzc: (16, 3, 64, 64) exact: True, image 0 is 3102 bytes
png: (16, 3, 64, 64) exact: True, image 0 is 2562 bytes
```

Both formats are exact. On this synthetic data PNG is smaller. FBZC is chosen for speed, because the GPU
decodes it, not for size, and [priming](../concepts/priming.md) measures which codec is faster on your GPU. In
the zoo, `detection_yolo` (primed, FBZC at 640) and `flow_raft` (PNG converted to FBZC) use it. nvCOMP was
not installed on the machine these examples ran on, so the FBZC decode here ran on the CPU.

## Bit depth and channels

By default `forebay.Image` delivers 8-bit RGB. Scans, microscopy and satellite images often store 16-bit or float
samples, one band or several. `forebay.Image(pixels=forebay.Pixels(channels=, dtype=))` keeps them: `dtype` is
`forebay.DType.UINT8`, `UINT16` or `FLOAT32`, and `channels=None` takes the number the images store, read from
the first image's header when the pipeline is built. The batch is then `[B, C, H, W]` of that dtype.

```python
--8<-- "snippets/images_pixels.py"
```

```text
raw: (16, 1, 64, 64) uint16
normalised: (16, 1, 64, 64) float32 mean -0.00, std 0.58
```

The decode threads decode each image at the requested layout, and it is cropped and resized on the GPU or the CPU
with the same filters as RGB images, so CPU and GPU batches agree. A JPEG read as one 8-bit channel is decoded
like an RGB one, only the crop and with DCT scaling; every other image is decoded whole. The conversions:

- 16-bit samples keep their values as `UINT16` and their high byte as `UINT8`; 8-bit samples become `UINT16`
  multiplied by 257. `FLOAT32` keeps the stored values, and float images convert to the integer dtypes rounded
  and clamped.
- Grey is repeated into three colour channels, and an alpha channel is added (opaque) or dropped to reach the
  requested count. Extra bands are never dropped: such an image fails to decode, and `batch["failures"]` counts
  it.
- `channels=1` converts colour images to grey, `0.299 R + 0.587 G + 0.114 B` rounded, as Pillow's `convert("L")`
  does. A JPEG stores its brightness separately from its colours, so its brightness is read as stored and the
  colours are not decoded; a level can differ slightly from one computed from the RGB pixels.

These layouts take the sizing transforms, an `HFlip` that follows them and `Normalize`, with one mean and one
standard deviation per channel on the `[0, 1]` scale (samples divided by 255 for `UINT8` and 65535 for
`UINT16`; floats as they are). The colour and other augmentations work on 8-bit RGB, and `pixels` other than
8-bit RGB need the CPU JPEG decoder, the `AUTO` format and no clips. To augment images and train on one grey
channel, read them as RGB and put [`forebay.Grayscale()`][forebay.Grayscale] after the colour transforms:

```python
--8<-- "snippets/images_grayscale.py"
```

```text
(16, 1, 64, 64) float32
```

## Aspect buckets

Variable-size training batches, as in Stable Diffusion fine-tuning or detection with padded inputs, group
images of similar shape so that no batch wastes pixels on padding. You give the plan a list of bucket sizes
`(h, w)`: `Plan(batching=forebay.Buckets(sizes=[(h, w), ...]))`. Each image goes to the bucket nearest its aspect ratio, computed from the `width` and `height`
attributes. Every batch holds a single bucket, and `batch["image"]` is `[B, 3, h, w]` for that bucket. The
crop mode applies per bucket, and `COVER` reproduces kohya. `batch["bucket"]` is the index of the batch's
bucket. Internally the plan becomes a window plan with a strict [`Homogeneous`][forebay.Homogeneous] rule,
so the plan needs no extra arguments.

```python
--8<-- "snippets/images_buckets.py"
```

```text
batches per shape over 24 steps: {(8, 3, 96, 96): 16, (8, 3, 64, 128): 5, (8, 3, 128, 64): 3}
bucket_of=...: (8, 3, 128, 64) bucket 2
SHORT_EDGE: (8, 3, 192, 192) image_size (h, w): [[110, 96], [96, 162], [105, 96]]
```

`Buckets(of=)` replaces the nearest-aspect choice with your own assignment, either a bucket index per row or
the name of an attribute. `sd_kohya` passes kohya's own assignment. Forebay's nearest-aspect rule agrees
with kohya's on 99.2% of images, and with `of=` the agreement is 100%. The nearest bucket is by log aspect
ratio by default; `Buckets(metric=forebay.BucketMetric.ASPECT)` takes the nearest width over height instead, as
musubi-tuner does.

The share of each bucket follows the data's aspect distribution (the toy images are random), so a batch
of a rare bucket takes longer to fill. Epochs are unaffected. Without `width` and `height` attributes and
without `of=`, a plan with `Buckets(sizes=)` raises when the pipeline is iterated.

## Detection canvases

[`forebay.ResizeShortestEdge`][forebay.ResizeShortestEdge] reproduces detectron2's
`ResizeShortestEdge(sizes, max_size, "choice")` followed by `ImageList` padding. The short side is resized to
one of the lengths in `sizes`, which holds 1 to 16 lengths and is drawn per image, and the long side is
capped at `max_size`. The images are placed top-left on one canvas, with zeros elsewhere.
[`forebay.Pad(multiple_of=32)`][forebay.Pad] rounds the canvas up to multiples of 32. `batch["image_size"]` is an `int64 [B, 2]` array with the `(h, w)` of
each image on the canvas. An `HFlip()` that follows mirrors half of them in the decoder.

With a window plan ([`forebay.StorageWindow`][forebay.StorageWindow]), the canvas is the largest resized size in the
batch, rounded up. Otherwise it is the largest canvas possible. In the example above, `max_size=192`
rounded to 32 is 192, so the batch is `192 x 192` even though no image fills it. `detection_lvis` uses
window plans with `Homogeneous("orient")` to get tight canvases.
[`forebay.sizing.short_edge_sizes`][forebay.sizing.short_edge_sizes] recomputes the resized shapes of items from the
seed, for moving boxes in a `.map` stage. `detection_yolo` sets `sizes`, `max_size` and `Pad(multiple_of=)` all
to 640 to get letterboxed 640 images for its mosaic.

## Several image columns

A second `forebay.Image` source with another column, `forebay.Pipeline(plan, forebay.Image(), forebay.Image("other"))`,
reads it over the same plan. Each source decodes its own column, and the batch holds both. Use this for frame pairs in optical flow, stereo, multi-camera rigs,
or an image and its mask. A second image's keys are its name, by default its column (`other`), and its crop box
(`other_crop`, `forebay.keys.meta_of("other", forebay.keys.ImageKey.CROP)`); `forebay.Image("other", name="b")`
delivers `b` and `b_crop`. A mask is an image with a role: `forebay.Image("mask", role=forebay.Role.MASK, belongs_to="image")`
follows the image's crops and flips, resized by nearest neighbour. It is delivered as `(B, 1, H, W)` with the values its
files store: the indices of a palette PNG (the format of Pascal VOC's masks), or the 8- or 16-bit samples of a grey
PNG or TIFF. A depth map stored as an image is read the same way, with `role=forebay.Role.DEPTH`. Masks that store classes as colours need `pixels=forebay.Pixels()`, which delivers `(B, 3, H, W)`.

```python
--8<-- "snippets/images_pairs.py"
```

```text
{'crop': (8, 4), 'image': (8, 3, 96, 96), 'other_crop': (8, 4), 'other': (8, 3, 96, 96)}
same crop box: True ; same pixels: True
```

Each image has its own format and its own sizing chain (`.transform(..., columns=["other"])`). Random draws
are keyed by seed and stream position, so two images make the *same* draws for an item, and images of the
same size get the same crop and flip. Give an image a `random_group` to
[draw apart from the others](#several-crops-of-one-image). Some pairs must be transformed jointly; in optical flow, for example,
a flip negates the flow's x component. Size both images with a plain `Resize((h, w))`, and declare each follower on its source, as
`forebay.Tensor("flow", role=forebay.Role.VECTOR_FIELD, belongs_to="img1")`, and a geometric transform in the
chain ([Transforms](augment.md)) moves all of them together by [`Role`][forebay.Role]. `flow_raft` does this with
`img1`, `img2` and a `flow` tensor. `av2_cbgs` reads seven image columns, one per camera, and `ava256` two, an
image and an average texture.

Sources run concurrently, each with its own decode threads, so a pipeline with many image columns costs the sum
of its columns.

## Several crops of one image

Self-supervised methods such as DINO, iBOT and DINOv2 compare several random crops of the same photo. Give one
[`forebay.Image`][forebay.Image] source per crop, all of the same column and each with a `name`. Forebay reads and
decodes the photo once, and cuts every crop from that decode.

```python
--8<-- "snippets/images_multicrop.py"
```

```text
large (8, 3, 224, 224)
small (24, 3, 96, 96)
mask  (8, 196) torch.bool
boxes differ: True
```

Images of one sample share their random choices unless you say otherwise. `random_group` is a label of your
choice that sets them apart: images with the same label crop, flip and change colour alike, and images with
different labels do so independently. Two images can share a label on purpose. For instance, a teacher's
crop without colour changes and a student's crop with them show the same region when both have the same label and the
same crop settings.

A mask, boxes or points follow the image that their `belongs_to` names, and take its random group. To deliver a mask for
each of two crops, read the mask column twice as well, as `forebay.Image("mask", name="a_mask", role=forebay.Role.MASK, belongs_to="a")` and
the same for `b`.

The images of one column are decoded once, so their decoding options (`format`, `jpeg`, `pixels` and the others)
must be equal, and the JPEG, JPEG 2000 and TIFF decoders on the GPU cannot be used with them. Neither can aspect buckets,
`forebay.ResizeShortestEdge` and clips. A JPEG is decoded at the resolution that the most detailed crop needs.

## Several images per sample

Multi-view 3D models such as VGGT train on scenes: a sample is a few random frames of one scene, and the number of frames
changes from step to step. Plan it with [`forebay.RandomRows`][forebay.RandomRows], which names the column that says which
scene a row belongs to.

```python
--8<-- "snippets/images_random_rows.py"
```

```text
0 (6, 4, 3, 48, 96) labels [3, 1, 2, 0, 3, 1]
1 (8, 2, 3, 64, 96) labels [0, 2, 3, 2, 0, 1, 1, 0]
2 (8, 2, 3, 64, 96) labels [3, 2, 3, 1, 0, 2, 0, 2]
3 (4, 6, 3, 48, 96) labels [3, 1, 2, 3]
```

`batch["image"]` is `[samples, rows, 3, height, width]`, and every other column has the same first two axes. An epoch reads
each scene once. The rows of a sample are all different, unless its scene has fewer than the step takes.
`replacement=True` draws each row from the whole scene instead, so that a sample can hold a row twice.

`global_batch_size` counts samples, as everywhere. `max_rows` limits the images of one GPU's batch, so a step of many
frames per scene has fewer scenes, and memory use stays level. Every GPU draws the same number of frames and the same size
in a step. With `max_rows`, the steps depend on the number of GPUs, and a run resumes on the number it was saved with.

[`forebay.RandomSize`][forebay.RandomSize] gives every step one of a list of output sizes, for the transforms whose own size is
`None`. It works without `RandomRows` too. It differs from [aspect buckets](#aspect-buckets), which group images by the
shape they have.

Transforms draw for each image. `same_in_sample=` of `ColorJitter` and `RandomGrayscale` is the probability that a sample's
images all get the same colours instead. A `.map` function receives the batch with both axes.

`RandomRows` reads images, tensors of one shape and fields. Weights, orders, rules and storage windows do not apply to it.

## Crops around a point

`RandomResizedCrop` places its box anywhere in the image. `at=forebay.Point("cx", "cy")` centres it on a point that two
columns of the dataset give, in pixels, such as a camera's principal point or the centre of an object. A box that would
reach past the image shrinks around the point.

`ratio=None` keeps the output's shape, so that nothing is stretched, and `scale` is then a fraction of the largest such
box that fits the image. Together they make the crops of a pinhole camera whose principal point stays in the middle:

```python
forebay.RandomResizedCrop((224, 224), scale=(0.4, 1.0), ratio=None, at=forebay.Point("cx", "cy"))
```

A depth map stored as 16-bit PNG follows its image with
`forebay.Image("depth", role=forebay.Role.DEPTH, belongs_to="image")`, resized by nearest neighbour with its values
kept, and a camera matrix with
`forebay.Tensor("K", dtype=forebay.DType.FLOAT32, shape=(3, 3), role=forebay.Role.INTRINSICS, belongs_to="image")`.

## Patches of an image

Satellite scenes, microscope slides and image restoration need detail that resizing would remove. Make a patch the
plan's sample instead, with [`forebay.Patches`][forebay.Patches], and the pixels arrive as they are stored.

```python
--8<-- "snippets/images_patches.py"
```

```text
(8, 3, 64, 64) torch.uint8
patch of item 0: [14, 162, 64, 64]
14173 patches of 256 images
```

`per_row` random patches are cut from each image in every epoch, each at a uniformly random place inside it. With
`at=forebay.Point("x", "y")` it is one patch per image, centred on a point that two columns give. With
`at=forebay.Grid()` the samples are instead all the patches of a grid, side by side or `stride` pixels apart, which
suits inference over whole images. A grid leaves out the strip at the right and bottom edges where no whole patch fits.

Every image of the pipeline is cut by the same patch: an image, its mask
(`forebay.Image("mask", role=forebay.Role.MASK, belongs_to="image")`) and a one-channel image
(`pixels=forebay.Pixels(channels=1)`) stay aligned, so the images of a row must have the same size. `batch["crop"]` holds
each patch as `[x, y, width, height]`. Flips and colour transforms follow as usual, but no resize, since the patch is
the size.

The plan places patches by the images' sizes, so the dataset needs `width` and `height` columns, and every image it reads
must be at least as large as the patch. Leave smaller images out with `Plan(where="width >= 64 and height >= 64")`.
Points and boxes with a role follow the patch, and those outside it keep their coordinates.

Each patch reads and decodes its image again. `Plan(shuffle=forebay.StorageWindow(reuse=n))` reads an image once for `n` of
its patches, and [priming](../concepts/priming.md) keeps the images at their own size. Patches of [volumes](augment.md#patches-of-volumes-3d) and
[arrays](arrays.md) use the same unit.

## Limits

- `forebay.Image` yields channels first: `uint8` `[B, 3, H, W]` RGB by default, or the `[B, C, H, W]` of
  [`Pixels`](#bit-depth-and-channels). Normalisation comes from `.transform(forebay.Normalize(...))`, other
  layouts from `.map`.
- Greyscale images and images with alpha are delivered as 3 channels unless `pixels` asks for another
  number ([Bit depth and channels](#bit-depth-and-channels)). Formats other than those above are not decoded.
- The `GPU` and `HARDWARE` JPEG decoders require `resize_on=GPU`.
- Video frames stored as JPEG rows are read as clips (see [Clips](clips.md)). The plan's samples are then
  runs of rows, not images.
