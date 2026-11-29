# Images

[`Pipeline.image`][forebay.Pipeline.image] reads a blob column of encoded images, decodes them, crops and
resizes each one, and delivers `batch["image"]` as `uint8 [B, 3, H, W]` on the GPU. Reads are byte ranges of
the encoded files; decoding is split between CPU threads and the GPU as you choose; no Python runs per
image. Photometric augmentation, normalisation and the like come after, with
[`.augment`](augment.md).

The smallest pipeline is in [Your first pipeline](../getting-started/first-pipeline.md). This page is
everything `.image()` takes. The examples use the toy ImageFolder from there, indexed together with each
image's `width` and `height` as attributes (`data/sized`), which crop boxes, aspect buckets and
detection canvases need; [`index_files`](ingest.md#files-and-folders) does not read image sizes, so give
them through [`index_table`](ingest.md#a-table-of-files-and-byte-ranges), a Lance ingest, or
[annotations](annotations.md).

```python
--8<-- "snippets/make_toy_sized.py"
```

## Crop modes

`crop=` is a [`forebay.Crop`][forebay.Crop]; each mode says which part of the source becomes the `size` output.
`batch["crop"]` is `float32 [B, 4]`, the box `(x, y, w, h)` of the source each item was cut from (NaN
without `width` / `height` attributes), which is what moves points and boxes with the image in a
`.map` stage.

| Mode | What it does | Typical use | Zoo entry |
|---|---|---|---|
| `RANDOM_RESIZED` (default) | `RandomResizedCrop(scale, ratio)` + flip | classification training | `image_cls_timm`, `clip_wds` train |
| `CENTER` | resize the short side to `crop_resize` (default `size * 8 / 7`), centre crop `size` | evaluation | `clip_wds` eval |
| `COVER` | scale to cover the output, centre crop, flip | aspect-bucketed training | `sd_kohya` |
| `NONE` | the whole image squashed to `size`; `letterbox=True` fits it inside with black bars | pairs, flow, multi-view, anything that crops later | `flow_raft`, `av2_cbgs`, `ava256` |
| `SHORT_EDGE` | short side to one of `short_edge`, long side capped at `max_size`, padded onto a batch canvas | detection | `detection_lvis`, `detection_yolo` |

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

Same output shape, different sources: the letterbox box extends past the image on the sides (negative
`x`): the bars. Details per mode:

- `RANDOM_RESIZED` takes `scale=(0.08, 1.0)` (area range) and `ratio=(3/4, 4/3)`; `flip=True` mirrors
  half the items. `image_cls_timm` uses the defaults; `clip_wds` narrows `scale` to `(0.9, 1.0)` as
  open_clip does.
- `CENTER` takes `crop_resize`: an int (the short side, aspect kept: torchvision `Resize(n)` +
  `CenterCrop`) or `(h, w)` to squash to first. `clip_wds` evaluates with `crop_resize=224`.
- `COVER` is kohya sd-scripts' aspect-bucket resize and trim (see [buckets](#aspect-buckets)).
- `NONE` is not a crop: the lane delivers the whole image so a later stage can crop, jointly with other
  columns (see [pairs](#several-image-lanes)). `letterbox=True` is FFmpeg `scale ... decrease` + `pad`, which
  SPDL's `load_image_batch` uses; with `buckets` the fit applies per bucket.
- `SHORT_EDGE` is described under [detection](#detection-canvases).

All draws (crop box, flip, short side) are a function of the plan's seed and the item's position in the
stream, not of thread timing, so a run repeats and resumes exactly.

## Decoding and resizing

Where the work happens is a choice with a speed cost and a small pixel difference.

| Option | Values | Meaning |
|---|---|---|
| `jpeg=` ([`forebay.Jpeg`][forebay.Jpeg]) | `CPU` (default) | decode threads decode only the crop's region with libjpeg-turbo, DCT-scaled toward the output size |
| | `GPU` | nvJPEG: decode threads run the Huffman decode, the GPU the IDCT and colour conversion of the whole image; CMYK and images nvJPEG cannot decode fall back to the CPU |
| | `HARDWARE` | a fixed `jpeg_share` of the items (chosen by a hash of their stream position) goes to batched nvJPEG workers (the JPEG engine on A100 / A30 / H100 / L4-class GPUs, nvJPEG's GPU-hybrid decode elsewhere); the rest decode on the CPU as `CPU`. Progressive, 4:1:0 / 4:1:1 and 12-bit JPEGs go to the CPU |
| `resize=` ([`forebay.Resize`][forebay.Resize]) | `AUTO` (default) | `GPU` on a CUDA device, `CPU` when the pipeline runs on the CPU |
| | `GPU` | decode threads decode only the crop; a kernel resizes on the lane's stream |
| | `CPU` | decode threads also resize, flip and lay out; the GPU receives a copy (on the CPU path: none). Every crop mode works here: letterbox bars and `SHORT_EDGE` canvases are black where the box leaves the image (its edge pixels weighted as the GPU kernel weighs them), clip boxes past the frame repeat its edge |
| `dct_scaling=` | `True` (default) | the CPU decode uses 1/2 to 1/8 IDCT scaling when the crop is much larger than the output |
| `interpolation=` ([`forebay.Interpolation`][forebay.Interpolation]) | `BILINEAR` (default) | forebay's footprint-averaged bilinear |
| | `BICUBIC` | PIL / torchvision antialiased bicubic (open_clip's and torchvision's default) |

`jpeg=GPU` and `HARDWARE` need `resize=forebay.Resize.GPU` and libnvjpeg (from the CUDA toolkit, or
`pip install nvidia-nvjpeg-cu13`). `jpeg_share` is part of the spec, not a tuned knob: it decides which
decoder an image always gets, and so its pixels (within IDCT rounding); [`forebay.tune`][forebay.tune] sweeps
`forebay.tuning.Image(hw_jpeg_batch=, hw_jpeg_workers=)` but never the share, and `pipe.explain()` reports how busy each side is.

Comparing every variant against the defaults on one batch:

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
```

The toy images are smooth gradients, so this shows the decoder rounding and not the filters' real
difference: bicubic against bilinear differs by more on natural images. Documented bounds: nvJPEG is within
the IDCT's rounding of the CPU decoder, at most 3 levels.

Which to pick is a measurement, not a rule. The zoo's baseline is the default (`CPU` decode, `GPU` resize):
decoding is then CPU bound at as many threads as cores, which [`forebay.tune`][forebay.tune] sets to the machine.
On the benchmark machine (RTX 2060 SUPER, which has no hardware JPEG engine) per-image nvJPEG was slower than
the CPU; the lever there is the engine on A100 / H100 class GPUs with `HARDWARE`, which is not measured
here ([Performance](../performance/index.md)). `pipe.explain()` says whether the decode threads or the GPU
bind.

## Formats

Encoded images are detected per image: `format=forebay.ImageFormat.AUTO` (default) takes JPEG and PNG, whatever
mix a column holds, and AVIF (`ava256` reads its camera AVIFs through this lane, decoded whole on the CPU).
`ImageFormat.FBZC` is for columns of FBZC blobs written with [`forebay.encode_blob`][forebay.encode_blob]:
lossless like PNG, and decompressed in chunks on the GPU with nvCOMP (`decompress=forebay.Decompress.AUTO` uses
it when `nvidia-libnvcomp-cu13` / `-cu12` is installed, else the CPU), so PCIe carries compressed bytes.
Only FBZC needs `format=`. WebP is a recognised [`forebay.Codec`][forebay.Codec] but this lane does not decode it
(see the limits).

```python
--8<-- "snippets/images_lossless.py"
```

```text
{'fbzc': 'fbzc', 'png': 'png'}
fbzc: (16, 3, 64, 64) exact: True, image 0 is 3102 bytes
png: (16, 3, 64, 64) exact: True, image 0 is 2562 bytes
```

Both are exact. On this synthetic data PNG is smaller; FBZC is chosen for speed (GPU decode), not size,
and [baking](../concepts/bake.md) measures which codec is faster on your GPU. `detection_yolo` (baked, FBZC at
640) and `flow_raft` (PNG to FBZC) use it in the zoo. nvCOMP is not installed on the machine these examples
ran on, so the FBZC decode here was on the CPU.

## Aspect buckets

Variable-size training batches (Stable Diffusion fine-tuning, detection with padded inputs) group images
of similar shape so no batch wastes pixels on padding. Give `buckets=[(h, w), ...]`: each image goes to the
bucket nearest its aspect ratio (from the `width` / `height` attributes), every batch holds one bucket, and
`batch["image"]` is `[B, 3, h, w]` of that bucket. The crop mode applies per bucket; `COVER` is kohya's.
`batch["bucket"]` is the index of the batch's bucket. Under the hood the plan becomes a window plan with
a strict [`Homogeneous`][forebay.Homogeneous] rule, so no extra plan arguments are needed.

```python
--8<-- "snippets/images_buckets.py"
```

```text
batches per shape over 24 steps: {(8, 3, 96, 96): 16, (8, 3, 64, 128): 5, (8, 3, 128, 64): 3}
bucket_of=...: (8, 3, 128, 64) bucket 2
SHORT_EDGE: (8, 3, 192, 192) image_size (h, w): [[147, 128], [96, 162], [105, 96]]
```

`bucket_of=` replaces the nearest-aspect choice: a bucket index per row, or the name of an attribute
(`sd_kohya` passes kohya's own assignment: forebay's nearest-aspect rule agrees with kohya's on 99.2% of
images, 100% with `bucket_of`).

The bucket shares follow the data's aspect distribution (the toy images are random), so a batch of
a rare bucket takes longer to fill; epochs are unaffected. Without `width` / `height` attributes and
without `bucket_of`, `.image(buckets=...)` raises when the pipeline is iterated.

## Detection canvases

`crop=forebay.Crop.SHORT_EDGE` is detectron2's `ResizeShortestEdge(short_edge, max_size, "choice")` followed by
`ImageList` padding: the short side is resized to one of the lengths in `short_edge` (1 to 16 of them,
drawn per image), the long side is capped at `max_size`, and the images are placed top-left on a canvas
whose side is rounded up to `size_divisibility`, zeros elsewhere. `batch["image_size"]` is `int64 [B, 2]`,
the `(h, w)` of each image on the canvas, and flips follow `flip`.

The canvas is the largest resized size in the batch rounded up (a window plan: [`forebay.Window`][forebay.Window]),
else the largest canvas possible: above, `max_size=192` rounded to 32 is 192, and the batch is `192 x 192`
even though no image fills it. `detection_lvis` uses window plans with `Homogeneous("orient")` for tight
canvases. `size` is ignored in this mode.
[`forebay.short_edge_sizes`][forebay.short_edge_sizes] recomputes the resized shapes of items from the seed (for
boxes in a `.map` stage), and `detection_yolo` uses the mode with `short_edge=max_size=size_divisibility=640`
to get letterboxed 640 images for its mosaic.

## Several image lanes

Calling `.image()` again with another `column` adds a lane over the same plan: each lane decodes its own
column, and the batch holds both. Use it for frame pairs (optical flow), stereo, multi-camera rigs, or an
image and its mask. A lane's keys are its column (`other`) and its crop box (`other.crop`).

```python
--8<-- "snippets/images_pairs.py"
```

```text
{'crop': (8, 4), 'image': (8, 3, 96, 96), 'other.crop': (8, 4), 'other': (8, 3, 96, 96)}
same crop box: True ; same pixels: True
```

Each lane has its own `crop`, `size` and format. Random draws are keyed by seed and stream position, so
two lanes make the *same* draws for an item: for same-sized images, the same crop and flip. For a pair
that must transform jointly (flow: a flip negates the flow's x component), keep both on `Crop.NONE` and let
[`.augment(..., columns=(...), targets={...})`](augment.md) apply one random geometric transform to all of them
by [`Role`][forebay.Role]; `flow_raft` does this with `img1`, `img2` and a `flow` tensor. `av2_cbgs` runs
seven lanes (cameras) and `ava256` two (an image and an average texture).

Lanes run concurrently, each with its own decode threads; a many-lane pipeline's cost is the sum of its
lanes.

## Limits

- The image lane yields `uint8` `[B, 3, H, W]` (RGB, channels first). Other layouts, dtypes and
  normalisation come from `.augment(forebay.Normalize(...))` or `.map`.
- Greyscale JPEG / PNG and RGBA PNG are delivered as 3 channels; there is no 4-channel or 16-bit output.
  Formats other than the above are not decoded.
- `jpeg=GPU` / `HARDWARE` require `resize=GPU`.
- Crop boxes (`batch["crop"]`) need `width` / `height` attributes, which `index_files` does not write.
- Video frames stored as JPEG rows are read with `clips=` (see [Clips](clips.md)); the plan's items are then
  units, not images.
