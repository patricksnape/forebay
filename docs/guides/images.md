# Images

[`Pipeline.image`][forebay.Pipeline.image] reads a blob column of encoded images. It decodes, crops and
resizes each image, and delivers `batch["image"]` as `uint8 [B, 3, H, W]` on the GPU. It reads only the
byte ranges of the encoded files, you choose how decoding is split between CPU threads and the GPU, and no
Python runs per image. Photometric augmentation, normalisation and similar steps come afterwards, in
[`.augment`](augment.md).

The smallest pipeline is in [Your first pipeline](../getting-started/first-pipeline.md); this page covers
everything `.image()` takes. The examples use the toy ImageFolder from that page, indexed as `data/sized`
with each image's `width` and `height` as attributes. Crop boxes, aspect buckets and detection canvases
need those sizes. [`index_files`](ingest.md#files-and-folders) does not read image sizes, so supply them
through [`index_table`](ingest.md#a-table-of-files-and-byte-ranges), a Lance ingest or
[annotations](annotations.md).

```python
--8<-- "snippets/make_toy_sized.py"
```

## Crop modes

The crop mode is a [`forebay.Crop`][forebay.Crop], and it decides which part of the source becomes the
output. The batch also holds `batch["crop"]`, a `float32 [B, 4]` array with the box `(x, y, w, h)` of the
source that each item was cut from. A `.map` stage uses it to move points and boxes along with the image.
The box is NaN when the dataset has no `width` and `height` attributes.

| Mode | What it does | Typical use | Zoo entry |
|---|---|---|---|
| `RANDOM_RESIZED` (default) | `RandomResizedCrop(scale, ratio)` + flip | classification training | `image_cls_timm`, `clip_wds` train |
| `CENTER` | resizes the short side to `crop_resize` (default `size * 8 / 7`), then centre-crops `size` | evaluation | `clip_wds` eval |
| `COVER` | scales to cover the output, centre-crops, flips | aspect-bucketed training | `sd_kohya` |
| `NONE` | squashes the whole image to `size`; `letterbox=True` fits it inside with black bars | pairs, flow, multi-view, anything that crops later | `flow_raft`, `av2_cbgs`, `ava256` |
| `SHORT_EDGE` | resizes the short side to one of `short_edge`, caps the long side at `max_size`, pads onto a batch canvas | detection | `detection_lvis`, `detection_yolo` |

```python
--8<-- "snippets/images_crops.py"
```

```text
source of item 0: 312 x 364
RANDOM_RESIZED  (8, 3, 96, 128)    torch.uint8  source box of item 0: [12, 69, 200, 153]
CENTER          (8, 3, 96, 128)    torch.uint8  source box of item 0: [19, 79, 274, 205]
COVER           (8, 3, 96, 128)    torch.uint8  source box of item 0: [0, 64, 312, 235]
NONE            (8, 3, 96, 128)    torch.uint8  source box of item 0: [0, 0, 312, 364]
NONE+letterbox  (8, 3, 96, 128)    torch.uint8  source box of item 0: [-87, 0, 485, 364]
```

Every mode gives the same output shape from a different part of the source. The letterbox box reaches
past the image on both sides, with a negative `x`, and that extra width is the black bars.

- `RANDOM_RESIZED` draws the crop's area from the range `(0.08, 1.0)` and its aspect ratio from
  `(3/4, 4/3)` by default, and mirrors half the items. `image_cls_timm` uses the defaults. `clip_wds`
  narrows the area range to `(0.9, 1.0)`, as open_clip does.
- `CENTER` first resizes the image. An integer resizes the short side and keeps the aspect ratio, as
  torchvision's `Resize(n)` followed by `CenterCrop` does; a pair `(h, w)` squashes the image to that size.
  forebay centres the crop exactly, while torchvision rounds the resized size and the crop offset to whole
  pixels, so the two can sit up to half an output pixel apart.
  `clip_wds` evaluates with `crop_resize=224`.
- `COVER` is the aspect-bucket resize and trim of kohya's sd-scripts (see [buckets](#aspect-buckets)).
- `NONE` does not crop. The lane delivers the whole image, so that a later stage can crop it jointly with
  other columns (see [pairs](#several-image-lanes)). Letterboxing matches FFmpeg's `scale ... decrease`
  followed by `pad`, which SPDL's `load_image_batch` uses. With aspect buckets, the image is fitted to its
  bucket.
- `SHORT_EDGE` is described under [detection](#detection-canvases).

Every random draw (crop box, flip, short side) depends only on the plan's seed and the item's position in
the stream, not on thread timing. A run therefore repeats and resumes exactly.

## Decoding and resizing

You choose where decoding and resizing happen. The choice costs or saves time, and it changes pixels by a
small amount.

| Option | Values | Meaning |
|---|---|---|
| `jpeg=` ([`forebay.Jpeg`][forebay.Jpeg]) | `CPU` (default) | the decode threads decode only the crop's region with libjpeg-turbo, DCT-scaled toward the output size |
| | `GPU` | nvJPEG: the decode threads run the Huffman decode and the GPU runs the IDCT and colour conversion of the whole image; CMYK images, and images nvJPEG cannot decode, fall back to the CPU |
| | `HARDWARE` | a fixed share of the items (`jpeg_share`, chosen by a hash of their stream position) goes to batched nvJPEG workers, which use the JPEG engine on A100, A30, H100 and L4-class GPUs and nvJPEG's GPU-hybrid decode elsewhere; the rest decode on the CPU as with `CPU`. Progressive, 4:1:0, 4:1:1 and 12-bit JPEGs go to the CPU |
| `resize=` ([`forebay.Resize`][forebay.Resize]) | `AUTO` (default) | `GPU` on a CUDA device, `CPU` when the pipeline runs on the CPU |
| | `GPU` | the decode threads decode only the crop, and a kernel resizes it on the lane's stream |
| | `CPU` | the decode threads also resize, flip and lay out the image, and the GPU receives a copy (on the CPU path there is no copy). Every crop mode works: letterbox bars and `SHORT_EDGE` canvases are black where the box leaves the image, with its edge pixels weighted as the GPU kernel weighs them, and clip boxes past the frame repeat its edge |
| `dct_scaling=` | `True` (default) | the CPU decode uses 1/2 to 1/8 IDCT scaling when the crop is much larger than the output |
| `interpolation=` ([`forebay.Interpolation`][forebay.Interpolation]) | `BILINEAR` (default) | forebay's footprint-averaged bilinear |
| | `BICUBIC` | PIL and torchvision antialiased bicubic, the default of open_clip and torchvision |
| | `AREA` | OpenCV's `INTER_AREA`: each output pixel averages the source pixels under it, weighted by overlap. It is how `forebay.prime` downscales, and the downscale of albumentations and many OpenCV pipelines |

The `GPU` and `HARDWARE` JPEG decoders need `resize=forebay.Resize.GPU` and libnvjpeg, which comes with
the CUDA toolkit or from `pip install nvidia-nvjpeg-cu13`. The hardware share is part of the data spec, not
a tuned knob, because it decides which decoder an image always gets and so its pixels (within IDCT
rounding). [`forebay.tune`][forebay.tune] sweeps the hardware decoder's batch size and worker count in
`forebay.tuning.Image(hw_jpeg_batch=, hw_jpeg_workers=)`, but never the share. `pipe.explain()` reports how
busy each side is.

The example compares every variant against the defaults on one batch:

```python
--8<-- "snippets/images_decoders.py"
```

```text
variant                    max |diff|  mean |diff|   (levels of 255, against the defaults)
jpeg=GPU (nvJPEG)                   2        0.183
jpeg=HARDWARE, share 0.5            2        0.083
resize=CPU                          1        0.179
dct_scaling=False                   2        0.178
BICUBIC                             1        0.094
AREA                                1        0.063
```

The toy images are smooth gradients, so this table shows decoder rounding rather than the real difference
between the filters. On natural images, bicubic and bilinear differ by more. The documented bound is that
nvJPEG stays within the IDCT's rounding of the CPU decoder, at most 3 levels.

Which option to pick is a matter of measurement, not a rule. The zoo's baseline is the default: CPU
decode with GPU resize. Decoding is then CPU bound with as many threads as cores, and
[`forebay.tune`][forebay.tune] sets the thread count for the machine. On the benchmark machine, an RTX 2060
SUPER with no hardware JPEG engine, per-image nvJPEG was slower than the CPU. The lever there is the
hardware engine on A100 and H100 class GPUs, which is not measured here
([Performance](../performance/index.md)). `pipe.explain()` says whether the decode threads or the GPU are
the bottleneck.

## Formats

The format of each encoded image is detected per image. The default, `forebay.ImageFormat.AUTO`, accepts
JPEG and PNG in any mix within a column, and AVIF; `ava256` reads its camera AVIFs through this lane, and
they are decoded whole on the CPU. `ImageFormat.FBZC` is for columns of FBZC blobs written with
[`forebay.encode_blob`][forebay.encode_blob]. FBZC is lossless like PNG, and it is decompressed in chunks
on the GPU with nvCOMP, so PCIe carries compressed bytes. The default decompression,
`forebay.Decompress.AUTO`, uses nvCOMP when `nvidia-libnvcomp-cu13` or `-cu12` is installed, and the CPU
otherwise. FBZC is the only format you have to name. WebP is a recognised [`forebay.Codec`][forebay.Codec],
but this lane does not decode it (see the limits).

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

## Aspect buckets

Variable-size training batches, as in Stable Diffusion fine-tuning or detection with padded inputs, group
images of similar shape so that no batch wastes pixels on padding. You give a list of bucket sizes
`(h, w)`. Each image goes to the bucket nearest its aspect ratio, computed from the `width` and `height`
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
SHORT_EDGE: (8, 3, 192, 192) image_size (h, w): [[147, 128], [96, 162], [105, 96]]
```

`bucket_of=` replaces the nearest-aspect choice with your own assignment, either a bucket index per row or
the name of an attribute. `sd_kohya` passes kohya's own assignment. forebay's nearest-aspect rule agrees
with kohya's on 99.2% of images, and with `bucket_of` the agreement is 100%.

The share of each bucket follows the data's aspect distribution (the toy images are random), so a batch
of a rare bucket takes longer to fill. Epochs are unaffected. Without `width` and `height` attributes and
without `bucket_of`, `.image(buckets=...)` raises when the pipeline is iterated.

## Detection canvases

`crop=forebay.Crop.SHORT_EDGE` reproduces detectron2's `ResizeShortestEdge(short_edge, max_size, "choice")`
followed by `ImageList` padding. The short side is resized to one of the lengths in `short_edge`, which
holds 1 to 16 lengths and is drawn per image, and the long side is capped at `max_size`. The images are
placed top-left on a canvas whose side is rounded up to `size_divisibility`, with zeros elsewhere.
`batch["image_size"]` is an `int64 [B, 2]` array with the `(h, w)` of each image on the canvas. Flips
follow the flip setting.

With a window plan ([`forebay.Window`][forebay.Window]), the canvas is the largest resized size in the
batch, rounded up. Otherwise it is the largest canvas possible. In the example above, `max_size=192`
rounded to 32 is 192, so the batch is `192 x 192` even though no image fills it. `detection_lvis` uses
window plans with `Homogeneous("orient")` to get tight canvases. This mode ignores `size`.
[`forebay.short_edge_sizes`][forebay.short_edge_sizes] recomputes the resized shapes of items from the
seed, for moving boxes in a `.map` stage. `detection_yolo` sets `short_edge`, `max_size` and
`size_divisibility` all to 640 to get letterboxed 640 images for its mosaic.

## Several image lanes

Calling `.image()` again with another column adds a second lane over the same plan. Each lane decodes its
own column, and the batch holds both. Use this for frame pairs in optical flow, stereo, multi-camera rigs,
or an image and its mask. A second lane's keys are its column name (`other`) and its crop box
(`other.crop`).

```python
--8<-- "snippets/images_pairs.py"
```

```text
{'crop': (8, 4), 'image': (8, 3, 96, 96), 'other.crop': (8, 4), 'other': (8, 3, 96, 96)}
same crop box: True ; same pixels: True
```

Each lane has its own crop mode, size and format. Random draws are keyed by seed and stream position, so
two lanes make the *same* draws for an item, and images of the same size get the same crop and flip. Some
pairs must be transformed jointly; in optical flow, for example, a flip negates the flow's x component.
Keep both lanes on `Crop.NONE`, and let [`.augment(..., columns=(...), targets={...})`](augment.md) apply
one random geometric transform to all of them by [`Role`][forebay.Role]. `flow_raft` does this with
`img1`, `img2` and a `flow` tensor. `av2_cbgs` runs seven lanes, one per camera, and `ava256` runs two, an
image and an average texture.

Lanes run concurrently, each with its own decode threads, so a pipeline with many lanes costs the sum of
its lanes.

## Limits

- The image lane yields `uint8` `[B, 3, H, W]`, RGB and channels first. Other layouts, dtypes and
  normalisation come from `.augment(forebay.Normalize(...))` or `.map`.
- Greyscale JPEG and PNG, and RGBA PNG, are delivered as 3 channels. There is no 4-channel or 16-bit
  output, and formats other than those above are not decoded.
- The `GPU` and `HARDWARE` JPEG decoders require `resize=GPU`.
- Crop boxes (`batch["crop"]`) need `width` and `height` attributes, which `index_files` does not write.
- Video frames stored as JPEG rows are read as clips (see [Clips](clips.md)). The plan's items are then
  units, not images.
