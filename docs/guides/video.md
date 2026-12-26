# Video

To train on short clips from a folder of videos, choose how many frames the model needs and
how far apart to sample them. [`forebay.Clips`][forebay.Clips] selects the frames.
[`forebay.Video`][forebay.Video] reads them from the original files and decodes them into a batch.

## The smallest pipeline

Start with eight MP4 files in `data/videos/<class>/`. The example reads four clips at a time.
Each clip contains eight frames, taking every other frame from the source video. The decoder
resizes each frame to 64 × 64 pixels.

To reproduce the output, run the setup below in an empty directory. You need `ffmpeg` on
your path, PyTorch and a CUDA GPU. The setup also creates the datasets for later examples.

<details markdown="1">
<summary>Generate the example videos and indexes</summary>

```python
--8<-- "snippets/make_toy_video.py"
```

</details>

```python
--8<-- "snippets/video_folder.py:folder"
```

```text
0 torch.Size([4, 8, 3, 64, 64]) torch.uint8 [0, 1, 0, 1] [1, 7, 3, 5]
  first clip: starts at 1.06 s, source frames [17, 19, 21, 23, 25, 27, 29, 31]
1 torch.Size([4, 8, 3, 64, 64]) torch.uint8 [1, 0, 1, 0] [6, 0, 4, 2]
  first clip: starts at 0.0 s, source frames [0, 2, 4, 6, 8, 10, 12, 14]
```

Read the shape `(4, 8, 3, 64, 64)` as clips, frames per clip, colour channels, height and width.
The lists after the dtype give the class labels and dataset rows. The first clip comes from
row 1. It starts at frame 17, about 1.06 seconds into a 16 fps video, and ends at frame 31.

By default, each epoch draws one random clip from each video. The seed determines where each
clip starts, so a restart reproduces the selection. Use these fields to match the decoded
frames to your annotations.

| key | what |
|---|---|
| `video` | `uint8 [B, T, 3, H, W]` |
| `row`, `position`, `unit` | the video's dataset row, the sample's position in the stream, and the span or window it came from (see [Spans and windows](#spans-and-windows-what-an-epoch-is-made-of)) |
| `start` | the clip's start in seconds: the presentation time of its first frame (with `offsets`, the anchor) |
| `frame` | `int64 [B, T]`: the source frame number of each output frame, `-1` for a padded one |
| `crop` | `[B, 4]` `(x, y, w, h)`: the region, in source pixels, that became the frame; NaN for a whole-frame clip |
| `flip` | with [`HFlip`][forebay.HFlip], whether each clip was mirrored: swap labels such as "left" and "right" where it is true |
| `bucket`, `short` | the size bucket of the batch, and the number of padded short videos in it |

Use `frame` to look up a per-frame label and `crop` to map its coordinates into the resized
frame. The `faces_star` example uses both for facial landmarks.

### Save an index for later runs

If you return to the same videos often, [index the folder once](#folders-of-videos-with-no-ingest).
Continue in the same Python session. Forebay writes a manifest and media indexes to
`data/vds_demo` and leaves the videos in place.

```python
--8<-- "snippets/video_folder.py:index"
```

```text
['_forebay', '_forebay_media']
{'duration': [6.0, 4.0, 6.0], 'fps': [16.0, 16.0, 16.0], 'frames': [96.0, 64.0, 96.0], 'width': [128.0, 128.0, 128.0]}
```

You can inspect each video's duration, frame rate, frame count and dimensions before decoding
a clip. To use this index, pass `indexed` in place of `folder` when you build the plan.

## Which frames: `frames`, `stride`, `fps`

Use `stride` when you care about frame numbers and `fps` when you care about elapsed time.
On a 16 fps video, `stride=2` gives eight frames per second. On a 30 fps video, the same stride
gives 15. Set `fps=8` to sample both videos at the same rate.

```python
--8<-- "snippets/video_sampling.py"
```

```text
stride=2      [43, 45, 47, 49, 51, 53, 55, 57]
fps=4         [35, 39, 43, 47, 51, 55, 59, 63]
offsets       [39, 43, 47, 59]
spread=2 s    [34, 38, 42, 47, 51, 56, 60, 65]
whole, row 0  [90, 91, 92, 93, 94, 95, -1, -1, -1, -1]
whole, row 1  [58, 59, 60, 61, 62, 63, -1, -1, -1, -1, -1, -1]
short=PAD     [60, 61, 62, 63, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]
```

| argument | frames of a clip |
|---|---|
| `frames=T` | `T` consecutive source frames |
| `frames=T, stride=s` | every `s`-th source frame; the clip spans `(T - 1) * s + 1` frames |
| `frames=T, fps=r` | `T` frames `1 / r` seconds apart, whatever the source rate, so a 30 fps and a 25 fps video give the same time span. Cannot be combined with `stride` |
| `offsets=[s0, s1, ...]` | frames at these seconds from an anchor; `frames = len(offsets)`. This is LeRobot's `delta_timestamps`: see [Offsets](#offsets-deltas-around-an-anchor) |
| `spread=S` | `T` frames spread over `S` seconds from the clip start, picked from the window's frames as `linspace(0, n - 1, T)` (SPDL's video classification sampling) |
| `whole=True` | every frame of the row or span from its start, in display order, up to `frames` |

A Wan-style VAE takes `4k + 1` frames, and you ask for them with `frames=81`; nothing else is needed.

A clip that runs past the end of the video is padded with the last frame, and the padded positions show
as `-1` in `batch["frame"]`. This is the default, `short=forebay.Short.PAD`. With
`short=forebay.Short.SKIP`, videos shorter than the clip are skipped and the batch is filled from the
next samples. Whole-video decoding gives complete videos at a fixed shape: each batch has `frames` slots,
and the unused slots repeat the last frame and show `-1`.

The alignment decides where clips start. The default, `at=forebay.Anywhere()`, lets a clip start
at any time. `at=forebay.Keyframe()` starts clips only on keyframes that leave room for the clip. This decodes less but gives
fewer distinct starts ([GOP](#gop-the-biggest-lever-for-random-access)).

## Decode paths

```python
--8<-- "snippets/video_decode.py"
```

```text
CPU     byte-identical to NVDEC: True
HYBRID  byte-identical to NVDEC: True
```

The decode mode, `forebay.Video(decode=)`, chooses who decodes. On a GPU, colour conversion and resizing run on the GPU in every
mode, so the batches are byte-identical whichever decoder made a clip.

| [`forebay.VideoDecode`][forebay.options.VideoDecode] | decodes on | use it when |
|---|---|---|
| `AUTO` (default) | `HYBRID` on a CUDA device, `CPU` when the pipeline runs on the CPU or the driver's NVDEC library is missing (with a warning) | |
| `NVDEC` | the GPU's NVDEC engine, with one decoder session per engine and at least 3 (`forebay.tuning.Video(sessions=)`) | the CPU cores are needed elsewhere (CPU-heavy `.map` stages or a `forebay.Python` source), NVDEC is not the limit, and NVDEC decodes every video's codec |
| `CPU` | libavcodec on CPU threads (`forebay.tuning.Video(cpu_decoders=)`): by default half the cores on a CUDA device, and the loader's threads on a CPU pipeline | no NVDEC, a busy GPU, or only codecs NVDEC lacks on your GPU |
| `HYBRID` | both, taking clips from one queue (`cpu_decoders` defaults to half the cores); clips of a codec NVDEC lacks go to the CPU threads | the default on a GPU: NVDEC and the idle cores both decode |

NVDEC is a fixed-function engine with its own throughput. A GPU has one or a few of them, and their
throughput does not scale with the number of SMs, so by default CPU threads decode alongside it. When a
pipeline is set to `NVDEC` and NVDEC is the bottleneck, `pipe.explain()` suggests `HYBRID`
([Explain and check](../concepts/explain.md)). Measured in the zoo on an RTX 2060 SUPER (1 NVDEC) with 12
CPU threads:

| entry | NVDEC | hybrid | CPU only |
|---|---|---|---|
| `faces_star` (300VW, 8 x 256² clips, B 8) | 146 clips/s | 334 clips/s | |
| `video_multiview` (K400 val, 15 views / video, with a decoded pool) | 307 views/s | 788 views/s (ingested) | |
| `lerobot_pusht` (AV1 mp4, 2 x 96² frames per clip, B 64) | not supported on this Turing GPU | | 29,092 clips/s |

The figures come from `zoo/README.md` and each entry's `bench.py`. pusht is AV1, decoded by libdav1d on 8
threads. Per-decode knobs that differ between machines live in [`forebay.Tuning`][forebay.Tuning], not in
the pipeline. [`forebay.tuning.Video`][forebay.tuning.Video] holds `sessions`, `cpu_decoders`,
`cpu_decode_nice` and `hybrid_extra_mb`, and `forebay.tune` sweeps them
([Tuning](../concepts/tuning.md)).

A pipeline can also run without a GPU, with `to_numpy()`, `to_torch("cpu")` or no `to_*()` call at all
([Outputs](../getting-started/outputs.md)). The CPU decode threads then also convert each frame to RGB and
resize it straight into the host batch. They use the GPU kernel's maths: bilinear sampling at pixel
centres, chroma at its own resolution, the stream's BT.601, BT.709 or BT.2020 matrix, crops, fit and pad.
The result is at most one level from the GPU path, on a few pixels. Neither path averages over the source pixels under an
output pixel, as the filters of [images](images.md#decoding-and-resizing) do. The conversion is vectorised, with
AVX2 where the CPU has it, and converts 7,400 frames/s per thread from 320p 4:2:0 to 224². Decoding
therefore dominates. K400 val (320p, 16 frames at 224², batch 8) runs at about 495 clips/s on a 6-core
Ryzen 5 3600 with its 12 threads. Several video columns, offsets, spans, buckets and the clip's audio work
as they do on a GPU. `NVDEC`, `HYBRID` and the GPU decoded pool (`forebay.tuning.Video(gpu_pool_mb=)`) need
a GPU and raise on the CPU.

### The bare decoder and `VideoOutput`

[`forebay.VideoOutput`][forebay.options.VideoOutput] is the output layout of the standalone decoder,
`forebay.VideoDecoder`. It decodes an elementary stream outside any pipeline, for example for a custom
streaming input, a test or a codec check. The pipeline's `forebay.Video` source always produces RGB `[T, 3, H, W]`.

```python
--8<-- "snippets/video_decoder.py"
```

```text
RGB        size=None: 64 frames, first (128, 128, 3) torch.uint8 on cuda:0
RGB        size=(64, 32): 64 frames, first (32, 64, 3) torch.uint8 on cuda:0
RGB_PLANAR size=None: 64 frames, first (3, 128, 128) torch.uint8 on cuda:0
NV12       size=None: 64 frames, first (192, 128) torch.uint8 on cuda:0
```

`RGB` is `[H, W, 3]` and `RGB_PLANAR` is `[3, H, W]`. `NV12` is the decoder's native layout, a luma plane
followed by interleaved chroma, `[1.5 H, W]`, with no colour conversion and no resize. Each frame is a GPU
tensor that is consumed once through `__dlpack__`. The decoder takes H.264 and HEVC (`forebay.Codec.H264`,
`forebay.Codec.HEVC`) in Annex-B form.

## Crops, `Fit` and sizes

```python
--8<-- "snippets/video_crop.py"
```

```text
whole frame  torch.Size([2, 4, 3, 64, 64]) [nan, nan, nan, nan]
box          [16.0, 16.0, 64.0, 64.0]
box, jitter  [-2.4, 26.1, 67.4, 67.4] [10.0, 5.1, 77.5, 77.5]
squash       torch.Size([2, 4, 3, 64, 96]) frame kept whole, stretched to 96 wide
contain      [-32.0, 0.0, 192.0, 128.0] red padding pixel [255, 0, 0] picture pixel [2, 0, 255]
span boxes   [[0.0, 0.0, 64.0, 64.0], [64.0, 64.0, 64.0, 64.0]]
```

- **No crop** (the default) resizes the whole frame to the output size. `forebay.Resize((h, w))` stretches
  it. `forebay.Resize((h, w), fit=forebay.Fit.CONTAIN)` keeps the aspect ratio and pads the frame, as a
  letterbox or pillarbox. The padding is black by default, or `fill=` a grey value or an `(r, g, b)` colour. The `crop` the
  batch reports is then the whole padded region in source pixels: `[-32, 0, 192, 128]` for a square
  frame in a 64 x 96 output.
- **A box per video**, [`CropBox("box")`][forebay.CropBox] as the first transform, reads the box from four numeric columns of the dataset,
  `box_x0`, `box_y0`, `box_x1`, `box_y1`, in source pixels.
- **A box per span**, `Clips(within="tracks")` with the same `CropBox("box")`, reads the box from the columns of an
  [annotation set](annotations.md) of spans, such as face tracks or objects. Multi-view crops are
  `Clips(views=forebay.ThreeViews(short))` ([below](#spans-and-windows-what-an-epoch-is-made-of)).
- **Jitter**, `CropBox(..., jitter=(scale, shift))`, perturbs the box by fractions of its size, using the
  planner's keys. A box is first expanded to the output's aspect ratio. Boxes that reach past the frame are padded
  with `Resize(fill=)`, which by default repeats the nearest edge pixel.

Every random draw is made once per clip, so all of a clip's frames are cropped and transformed alike. That
holds for the plan's crop and jitter, and for every op of `.transform` on the clip: a random crop, flip or
affine moves every frame the same way, colour jitter shifts every frame the same amount, and boxes or
keypoints on the frames move with them. A clip's motion is never mixed with augmentation jitter between its
frames.

The crop and the resize happen in the colour-conversion pass, so only the pixels you keep are converted.
NVDEC still decodes whole frames, because the codec has no partial decode. A crop therefore saves
conversion work, not decode work. To save decode work, cut each track into its own small cropped video and
prime it. In `faces_star`, the per-track videos hold the face box x 1.2 at 308², about 13% of the source
pixels. They run at 1,674 clips/s, against 334/s for hybrid decode of the original (`zoo/README.md`).

### Several sizes: buckets

`Plan(batching=forebay.Buckets(sizes=[(H, W), (H, W), ...]))`, or `(frames, H, W)` triples, makes the batch shape
bucketed. Every video goes to the shape nearest its aspect ratio, or to the bucket you give it with `of=`, one index
per video or the name of a column that holds it. Every batch holds a single shape. A sizing transform then takes no size, as in
`forebay.Resize(None, fit=forebay.Fit.CONTAIN)`; without one, each clip is stretched to its bucket.

```python
--8<-- "snippets/video_sizes.py"
```

```text
0 (3, 4, 3, 96, 96) bucket 0 rows [0, 2, 4]
1 (3, 4, 3, 64, 128) bucket 1 rows [1, 3, 5]
0 (3, 8, 3, 96, 96)
1 (3, 4, 3, 64, 128)
```

The square videos (the even rows) go to the 96 x 96 bucket, and the 192 x 96 ones go to 64 x 128. Each
batch is filled from a single bucket, so a bucket that fills slowly delays its batches. Plan the
batches per bucket with [`plan.view`](plan-view.md) (`batches_per_bucket`).

## GOP: the biggest lever for random access

A video is stored as groups of pictures (GOPs): a keyframe, then frames that depend on it. To show frame
17, the decoder starts at the keyframe before it and decodes every frame in between, which is the lead-in.
With a keyframe every 2 s, which many encoders produce, a clip of 0.5 s decodes about twice the frames it
shows.

There are three levers, and the plan view's `decoded_per_shown` shows the effect of each:

1. Keyframe-aligned starts (`Clips(at=forebay.Keyframe())`) remove the lead-in, but the starts fall on the GOP
   grid, one per GOP per video.
2. A shorter GOP at encode time shrinks the lead-in, and the file grows.
3. Both together.

[`forebay.writer.Video`][forebay.writer.Video] is a transcode spec for [`forebay.prime`][forebay.prime]: H.264 with a
keyframe every `gop` seconds, optionally at a smaller short side.
[`forebay.gop.choose_gop`][forebay.gop.choose_gop] picks the GOP by measurement rather than by a model. It
re-encodes a sample of your videos at every candidate GOP, plans your pipeline's own clips over each, and
counts decoded frames exactly from the media. The winner is the cheapest decode whose size stays within
the byte budget, by default 1.3 times the smallest re-encode's bytes. Ties go to the longer GOP.

```python
--8<-- "snippets/video_gop.py"
```

```text
source, GOP 2 s, Anywhere: 2.05 frames decoded per frame shown
source, GOP 2 s, Keyframe: 1.16 frames decoded per frame shown
GOP selection: 4 videos re-encoded per candidate, 80 planned clips each
  gop      bytes/s   x smallest  decoded/clip  decoded/shown  NVDEC ms/clip  starts/s
  source        23 kB     0.92x         17.4          2.18          2.64      0.50
  0.25 s        36 kB     1.44x          9.4          1.17          1.42      4.00
  0.5 s         29 kB     1.19x         10.8          1.35          1.63      2.00  <- chosen
  1 s           26 kB     1.06x         12.9          1.61          1.95      1.00
  2 s           25 kB     1.00x         17.4          2.18          2.63      0.50
  chosen: the cheapest decode within 1.3x the smallest re-encode's bytes
primed,  GOP 0.5 s, Anywhere: 1.34 frames decoded per frame shown
primed,  GOP 0.5 s, Keyframe: 1.0 frames decoded per frame shown
```

The toy source has a 2 s GOP, so random starts decode 2.05 frames per frame shown. Re-encoding at 0.5 s
costs 19% more bytes and brings this down to 1.34, or to 1.0 with keyframe-aligned starts, where no frame
is wasted. `starts/s` is the number of distinct keyframe starts per second of video. Keyframe-aligned
starts can only choose from these, so a 2 s GOP gives a 4 s video only two start points. For
keyframe-aligned pipelines, `forebay.writer.Video(min_starts_per_s=)` (default 1.0 for them) keeps `choose_gop`
from choosing a GOP that makes starts too coarse. The bytes column is for tiny 128 x 128 toy clips, and
real numbers depend on the content. `explain` quotes +33% bytes for a 0.5 s GOP on K400 at 320p, CRF 20.

`forebay.prime(source, dataset_dir, transcode={"media": forebay.writer.Video(gop=forebay.options.Gop.AUTO, pipeline=pipe)})` runs the
choice and the re-encode in one go. `forebay.options.Gop.PER_VIDEO` chooses one GOP per video under the same byte
budget. [Priming](../concepts/priming.md) covers the rest of `prime`: ordering, resume and verification. To
re-encode on the way into a packed dataset instead, run
`forebay.ingest.video("data/ds", "videos/", gop=0.5)` ([Getting data in](ingest.md)).

## Folders of videos with no ingest

`forebay.Dataset("videos/", kind=forebay.SourceKind.FOLDER)` reads a plain folder of video files, local or
`s3://`, with no ingest step. The examples above use it. `forebay.Fields("label")` delivers each video's first
sub-directory as its label. The first time a video is touched, Forebay reads its packet table, builds its media
index (keyframes, frame timeline and byte offsets), and caches it in `~/.cache/forebay/index`. An S3 object is downloaded whole,
once, to do this. `explain()` reports the cost and what ingesting would save:

```text
source: folder (local): 8 videos in 8 objects, 0.8 MB; 8 units per epoch
...
4. Ingest the folder once into a packed dataset (indexes built once, travel with the data)
   why: 8 videos were indexed on the fly (29 ms each, 0 s of process time); indexing kept ~1.1 CPU cores busy
```

This is `pipe.explain()` on the toy folder, on this machine. A folder source has three costs. The first
epoch spends indexing time on every video, about 30 ms each here (5 ms when indexed one at a time), so a
large bucket is still better ingested once than indexed on the fly on every machine. The cache is per
machine and not shared. There is no manifest, so
`forebay.attributes(ds)` (the planner columns `duration`, `fps`, `width` and so on), annotation sets and
clips placed from the manifest (`Clips(at=forebay.Even())`, `at=forebay.Grid()`, `views=`) fail on a folder source.
`Clips(tile=)` works.

`forebay.index.files` keeps the files where they are and writes the manifest and the per-file media indexes next
to the dataset, once. `video_folder.py` above does this and prints the planner columns it gets:
`duration`, `fps`, `frames`, `width`, `height` and `video_codec`. For a packed dataset, or to re-encode,
use [`forebay.ingest.video`][forebay.ingest.video]. [Getting data in](ingest.md) lists all the options.

## Spans and windows: what an epoch is made of

By default an epoch is one clip per video. Other arguments of [`forebay.Clips`][forebay.Clips] change what
the samples are:

```python
--8<-- "snippets/video_units.py"
```

```text
videos   units [1, 7, 3, 5] rows [1, 7, 3, 5] starts [1.25, 2.44, 1.56, 0.62]
segments units [0, 1, 2, 3] rows [0, 0, 0, 1] starts [0.81, 2.56, 4.31, 0.69]
table    units [0, 1, 2] rows [3, 3, 5] starts [0.25, 2.56, 1.0]
multiview 36 units; batch rows [0, 0, 0, 0, 0, 0]
  video 1 (192 x 96): clip starts [0.75, 0.75, 0.75, 2.25, 2.25, 2.25] crop x0 [0, 96, 48, 0, 96, 48]
```

- **`Clips()`** gives one sample per video.
- **`Clips(tile=forebay.Tile(seconds, stride=None, min_tail=None))`** cuts every video into windows of
  `seconds`, one every `stride` seconds, so long videos contribute more clips per epoch. A trailing
  remainder of at least `min_tail` seconds (default `seconds / 2`) gets a last window that ends at the
  video's end. The clip's start is drawn inside its window.
- **`Clips(within="scenes")`** takes clips from the spans of an [annotation set](annotations.md): scenes,
  events, captions or face tracks (with a box, for `crop=`). `within=` and `tile=` together cut each span
  into windows.
- **`Clips(frames=F, at=forebay.Grid())`** makes back-to-back clips that cover every frame of every video once
  ([below](#every-frame-of-every-video-evaluation)).
- **`Clips(per_row=K, at=forebay.Even(), views=forebay.ThreeViews(short))`** sets up test-time
  multi-view evaluation, as mmaction2's `SampleFrames(test_mode)` with `ThreeCrop` does. It places `K` clips
  at the centres of equal parts of each video, each with three square views: first, last and centre along
  the long side. `forebay.CenterView(short)` gives one central view. Samples run in video order and each
  clip is exactly `frames` long, with no slack to draw a start in. A plan with
  `Plan(shuffle=forebay.Shuffle.NONE, global_batch_size=k * K * 3)` therefore puts the views of `k` videos in
  one batch, and `batch["row"]` groups them. Clips past a video's end repeat the last frame, whereas
  mmaction loops. `zoo/video_multiview` checks this against mmaction2: frame indices and crop boxes are
  equal for 300 of 300 views, and pixels are within 1.3 levels (mean).

`where=`, `weights=` and rules apply to the samples: a span or window has its video's attributes plus its own
columns. The batch key `unit` says which span or window a clip came from.

### Every frame of every video: evaluation

Training draws random clips. Evaluation often has to see every frame of every test video exactly once, in
order, as in landmark tracking, per-frame detection or video VAEs.
`Clips(frames=F, at=forebay.Grid())` cuts each video into back-to-back chunks of `F` frames, using the frame counts
and rates in the manifest, and decodes every frame of each chunk. Two more plan settings deliver them whole:

- `shuffle=forebay.Shuffle.NONE` goes video by video and chunk by chunk.
- `last=forebay.Last.PARTIAL` ends the epoch without wrapping round to the first video.

```python
--8<-- "snippets/video_chunks.py"
```

```text
26 chunks in 7 steps
video 0 frames 96 each once, in order: True
video 1 frames 64 each once, in order: True
video 2 frames 96 each once, in order: True
```

A video's last chunk is shorter. Its missing frames repeat the last one and have `batch["frame"]` set to
-1. `batch["frame"]` is each frame's index in its video, so per-frame labels such as landmarks or boxes
join on `(batch["row"], batch["frame"])`. Chunk boundaries fall half a frame before each chunk's first
frame. Timestamps that drift by less than half a frame, through rounding or NTSC rates such as 29.97,
therefore still give every frame once. The training pipeline over the same dataset is the usual one, with
`units=forebay.Clips(..., tile=forebay.Tile(...))` and random clips. The plan's `where=` filter picks the
evaluation videos.

### Decoded pools

Several samples of the same video often show the same frames, for example the three crops of a multi-view
clip, or a keyframe-aligned clip drawn again in an oversampled video. The GPU decoded pool,
`forebay.Tuning(video=forebay.tuning.Video(gpu_pool_mb=...))`, keeps a clip's shown frames at full
resolution in VRAM, so later uses of those frames skip the decode.

```python
--8<-- "snippets/video_pool.py"
```

```text
no pool         frames decoded per shown 3.50, GETs per clip 1.00
gpu_pool_mb=64  frames decoded per shown 1.17, GETs per clip 0.33
same pixels: True
```

The pool is a loader knob, not part of the data spec, so outputs never depend on it. `plan.view` models
its hits; here the three crops of each clip decode once. Random starts do not repeat, so they do not hit
the pool. In the zoo, the pool takes `video_multiview` from 112 to 307 views/s on the original files
(`zoo/README.md`), and to 788/s with hybrid decode on ingested files. It is off by default, because it
uses VRAM.

## Several video columns: cameras

A dataset can have several video columns, with one file per camera per row. One pipeline then has one
`forebay.Video` source per column, each with a `name=` of its own:
`forebay.Pipeline(plan, forebay.Video("front", name="front"), forebay.Video("side", name="side"))`. The
sources share the plan, so they get the same samples and the same draws. Each clip's start is drawn on the first
camera's video, its length and its keyframes, and every camera shows that moment, so the cameras stay synchronised.
A camera whose video ends earlier repeats its last frame.

```python
--8<-- "snippets/video_cameras.py"
```

```text
{'front': (2, 4, 3, 32, 32), 'row': (2,), 'position': (2,), 'epoch': (2,), 'start': (2,), 'front_frame': (2, 4), 'front_crop': (2, 4), 'unit': (2,), 'side': (2, 4, 3, 48, 48), 'side_frame': (2, 4), 'side_crop': (2, 4), 'draw': (2,)}
rows [3, 1] start [1.69, 1.31]
```

Each camera's keys come from its name: the clip is `batch[name]` and its frames, crops and audio are
`batch[forebay.keys.camera_key(name, key)]` (`front`, `front_frame`, `front_crop`). A `Video` without a `name=`
delivers `video`, whatever the column is called, so two cameras without names raise. A transform of several
cameras names them with `columns=`. Each column has its own size, frame
count and crop. With `Plan(batching=forebay.Buckets(...))`, every camera of a clip takes that clip's bucket: the one
nearest the first camera's aspect ratio (or `Buckets(of=)`), so each step holds one bucket in every camera. The
dataset is built by
`forebay.index.table(..., file_columns={"front": File(), "side": File()})` (see `make_toy_video.py` above), which indexes
every video file column in place. In the zoo, `lerobot_pusht` and `av2_cbgs` use several video columns.

## Offsets: deltas around an anchor

Robot policies and sequence models want inputs such as the image 0.1 s ago and now, the state one step ago
and now, and the next 16 actions. LeRobot calls these `delta_timestamps`. In LeRobot's layout the dataset has
one row per frame: a column names the shared video, `timestamp` is the frame's time in it, and
`episode_index` groups the rows into episodes. Forebay has two halves that share the plan:

- `Clips(offsets=[...], at=forebay.RowTime("timestamp", clamp="episode_index"))` makes one clip per row, with frames at these
  *seconds* from the row's time. A frame before its episode's first row or after its last repeats the edge
  frame and shows `-1` in `batch["frame"]`.
- `forebay.Fields(column, rows=forebay.RowOffsets(deltas, group="episode_index"))` reads a column at
  neighbour *rows*, `deltas` from the sample's own within its episode, as `batch[column]` of shape
  `(B, len(deltas), ...)`. A neighbour past either end of the episode repeats the edge row and is marked in
  `batch[forebay.keys.is_pad_of(column)]`.

The two share only the idea: one works in seconds on a video, the other in rows of the dataset.

```python
--8<-- "snippets/video_offsets.py"
```

```text
rows [0, 1, 2, 3] 
  frame [[-1, 8], [-1, 9], [8, 10], [9, 11]] 
  state [[0.0, 0.0], [0.0, 1.0], [0.0, 2.0], [1.0, 3.0]] 
  pad   [[True, False], [True, False], [False, False], [False, False]]
rows [24, 25, 26, 27] 
  frame [[-1, 32], [-1, 33], [32, 34], [33, 35]] 
  state [[24.0, 24.0], [24.0, 25.0], [24.0, 26.0], [25.0, 27.0]] 
  pad   [[True, False], [True, False], [False, False], [False, False]]
```

Here one video holds two episodes, at 0.5-2.0 s and 2.0-3.5 s, and the dataset has one row per frame with a
`state` column. At the start of episode 1 (rows 24-27), the frame 0.125 s earlier would belong to episode 0,
so it is `-1`. The state row before it is clamped to the episode's first row and marked in its padding mask.
This is the whole of `zoo/lerobot_pusht`: a 206-episode AV1 mp4 read with
`Clips(frames=2, offsets=(-0.1, 0), at=RowTime("timestamp", clamp="episode_index"))`,
`Fields("observation.state", rows=RowOffsets([-1, 0], group="episode_index"))` and
`Fields("action", rows=RowOffsets(range(-1, 15), group="episode_index"))`. It is checked equal to LeRobot's
batches, exactly for state, actions and the padding masks, and to 0.36 levels for frames. It runs at 29,092
clips/s with CPU AV1 decode on a Ryzen 5 3600.

## Audio with the clip

`forebay.Video(audio=forebay.ClipAudio(rate=16000))` adds the clip's own audio window, sample-accurate. See
[Audio](audio.md).

## Features with the clip

Attach a tensor column to each clip with a [`forebay.Tensor`][forebay.Tensor] source beside the video.
Use a rate for features that change over time, such as speech embeddings. Omit the rate for a
value shared by every clip from the video, such as a caption embedding.

```python
plan = forebay.Plan(ds, global_batch_size=8, seed=0, units=forebay.Clips(frames=81, fps=16))
pipe = (
    forebay.Pipeline(
        plan,
        forebay.Video(audio=forebay.ClipAudio(rate=16000)),
        forebay.Tensor("wav2vec", dtype=forebay.DType.FLOAT16, shape=(1024,), rate=50),
        forebay.Tensor("caption_emb", dtype=forebay.DType.BFLOAT16, shape=(None, 4096), pad=512),
    )
    .transform(forebay.Resize((480, 832)))
    .to_torch("cuda:0")
)
```

| Output | What one batch contains |
|---|---|
| `wav2vec` | Eight windows of 1,024-element vectors. Each window starts at feature row `round(start * 50)` and contains `round(81 / 16 * 50)` rows. |
| `wav2vec_len` | The number of valid feature rows per clip. Positions past the end of the source contain zeros. |
| `caption_emb` | Eight caption embeddings with space for 512 rows of 4,096 elements each. Every clip from the same video reads the same caption. |
| `caption_emb_len` | The number of caption rows delivered for each item, up to 512. Short captions are zero-padded. |

`start` is the presentation time of the clip's first frame, in seconds, and the audio and feature windows
start there too. For feature windows with a frame stride, give `seconds` explicitly. Forebay reads the stored
bytes as the dtype and row shape you declare, so declare the ones the column was written with. [Priming](../concepts/priming.md) carries these columns into the prepared
dataset. The [TalkVerse recipe](../examples/s2v_talkverse.md) combines video, synchronized audio
and a variable-length caption embedding in a training batch.

## Limits

- NVDEC decodes whole frames, whatever the crop. Region-of-interest decode needs the
  [clips path](clips.md) (JPEG rows) or a re-encoded cropped video.
- NVDEC decodes H.264 and HEVC, and on some GPUs AV1: the RTX 30 and 40 series, A10, L4 and L40S decode it, the
  A100 and H100 do not. The CPU threads decode those and VP9, VP8 and
  MPEG-4 Part 2 too: `AUTO` and `HYBRID` send the clips of a codec your GPU's NVDEC lacks to them, and
  `decode=forebay.VideoDecode.NVDEC` raises at the first such clip: decode on the CPU, or transcode the
  column to H.264 when priming with [`forebay.writer.Video`][forebay.writer.Video]. No decoder takes a
  video in another codec, or in more than 8 bits or 4:2:2. Indexing names such videos, and their samples fail; convert
  them with `ffmpeg -i in.mp4 -c:v libx264 -pix_fmt yuv420p out.mp4`.
- A video with a rotation in its display matrix, as phones write, is delivered upright. Its `width`, `height` and
  `crop` are those of the upright frame. Rotations are rounded to quarter turns, and mirroring is ignored.
- A folder source has no manifest, so `forebay.attributes`, annotation sets and multi-view clips are
  unavailable. Index the folder to use them.
- Keyframe-aligned clip starts (`align=KEYFRAME`) are as coarse as the GOP. Check `starts_per_s`.
- A batch has a single shape unless the plan has `batching=forebay.Buckets(...)`. Several video columns share the
  first column's buckets.
