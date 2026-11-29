# Video

[`Pipeline.video`][forebay.Pipeline.video] turns a plan over videos into batches of clips: decode
`frames` frames from a window of each video on NVDEC (or the CPU), convert colour, crop and resize on
the GPU, and hand over `uint8 [B, T, 3, H, W]`. It reads the files in place with ranged reads, so the
use case is "I have a folder of mp4s on disk or S3 and want clips from them, now".

The examples on this page use toy videos made with `ffmpeg` (8 H.264 videos of 4 or 6 s at 128 x 128,
16 fps, a keyframe every 2 s, plus a few other sets). They are small enough that numbers such as
throughput mean nothing here; the claims about speed come from the [zoo](../examples/index.md) and say
where they were measured.

```python
--8<-- "snippets/make_toy_video.py"
```

## The smallest pipeline

```python
--8<-- "snippets/video_folder.py"
```

```text
0 torch.Size([4, 8, 3, 64, 64]) torch.uint8 [0, 1, 0, 1] [1, 7, 3, 5]
  first clip: starts at 1.09 s, source frames [17, 19, 21, 23, 25, 27, 29, 31]
1 torch.Size([4, 8, 3, 64, 64]) torch.uint8 [1, 0, 1, 0] [6, 0, 4, 2]
  first clip: starts at 0.02 s, source frames [0, 2, 4, 6, 8, 10, 12, 14]
['_forebay', '_forebay_media']
{'duration': [6.0, 4.0, 6.0], 'fps': [16.0, 16.0, 16.0], 'frames': [96.0, 64.0, 96.0], 'width': [128.0, 128.0, 128.0]}
```

By default every video is one plan item and each step draws a random clip from each: a random start
anywhere in the video (the start is a draw keyed by the plan seed, so resume and multi-GPU see the same
clips). The batch holds:

| key | what |
|---|---|
| `video` | `uint8 [B, T, 3, H, W]` |
| `label` | the dataset's label column (the first sub-directory of a folder source) |
| `row`, `position`, `unit` | the video's dataset row, the item's position in the epoch, the unit it came from (see [Units](#units-what-an-epoch-is-made-of)) |
| `start` | the clip's start in seconds |
| `frame` | `int64 [B, T]`: the source frame number of each output frame; `-1` for a padded one |
| `crop` | `[B, 4]` `(x, y, w, h)` in source pixels of the region that became the frame; NaN for a whole-frame clip |
| `bucket`, `short` | the size bucket of the batch, the number of padded short videos in it |

`frame` and `crop` are what lets you map a per-frame label (landmarks, boxes, actions) into the
output: see `zoo/faces_star` below.

## Which frames: `frames`, `stride`, `fps`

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
| `frames=T, fps=r` | `T` frames `1 / r` seconds apart, whatever the source rate (a 30 fps and a 25 fps video give the same time span). Not together with `stride` |
| `offsets=[s0, s1, ...]` | frames at these seconds from an anchor; `frames = len(offsets)`. LeRobot `delta_timestamps`: see [Offsets](#offsets-deltas-around-an-anchor) |
| `spread=S` | `T` frames spread over `S` seconds from the clip start: the window's frames picked as `linspace(0, n - 1, T)` (SPDL's video classification sampling) |
| `whole=True` | every frame of the unit from its start, in display order, up to `frames` |

`frames=81` is how you ask for the `4k + 1` frames a Wan-style VAE takes; nothing special.

A clip that runs past the end of the video is padded with the last frame and the padded positions show
as `-1` in `batch["frame"]` (`short=forebay.Short.PAD`, the default). With `short=forebay.Short.SKIP` videos
shorter than the clip are skipped and the batch is filled from the next items. `whole=True` is the
fixed-shape way to decode complete videos: batches have `frames` slots, the unused ones repeat the last
frame and show `-1`.

Starts: `align=forebay.Align.RANDOM` (default) starts a clip at any time. `align=forebay.Align.KEYFRAME` starts
only on keyframes that leave room for the clip: less decode, fewer distinct starts
([GOP](#gop-the-biggest-lever-for-random-access)).

## Decode paths

```python
--8<-- "snippets/video_decode.py"
```

```text
CPU     byte-identical to NVDEC: True
HYBRID  byte-identical to NVDEC: True
```

`decode=` chooses who decodes; on a GPU colour conversion and resize run on the GPU in every mode, so the
batches are byte-identical whichever decoder made a clip.

| [`forebay.VideoDecode`][forebay.options.VideoDecode] | decodes on | use it when |
|---|---|---|
| `AUTO` (default) | `HYBRID` on a CUDA device, `CPU` when the pipeline runs on the CPU | |
| `NVDEC` | the GPU's NVDEC engine, 3 decoder sessions per lane (`forebay.tuning.Video(sessions=)`) | the CPU cores are needed elsewhere (CPU-heavy `.map` / `.python` stages) and NVDEC is not the limit |
| `CPU` | libavcodec on `cpu_threads` threads (default half the cores on a CUDA device; on a CPU pipeline the pipeline's `threads`, all cores by default) | codecs NVDEC lacks on your GPU (AV1 before Ampere: libdav1d), no NVDEC, or a GPU that is busy |
| `HYBRID` | both, taking clips from one queue (`cpu_threads`: half the cores by default) | the default on a GPU: NVDEC and the idle cores both decode |

NVDEC is a fixed-function engine with its own throughput, one or a few per GPU, not scaled by the number
of SMs, so by default the CPU threads decode next to it. A pipeline set to `NVDEC` whose NVDEC is the
bottleneck gets `HYBRID` suggested by `pipe.explain()` ([Explain and check](../concepts/explain.md)). Measured in the zoo on an RTX 2060 SUPER (1 NVDEC) and 12
CPU threads:

| entry | NVDEC | hybrid | CPU only |
|---|---|---|---|
| `faces_star` (300VW, 8 x 256² clips, B 8) | 146 clips/s | 334 clips/s | |
| `video_multiview` (K400 val, 15 views / video, with a decoded pool) | 307 views/s | 788 views/s (ingested) | |
| `lerobot_pusht` (AV1 mp4, 2 x 96² frames per clip, B 64) | not supported on this Turing GPU | | 29,092 clips/s |

(`zoo/README.md`, `bench.py` per entry; pusht is AV1, decoded by libdav1d
on 8 threads.) Per-decode knobs that machines disagree on live in [`forebay.Tuning`][forebay.Tuning]
([`forebay.tuning.Video`][forebay.tuning.Video]: `sessions`, `cpu_decoders`, `cpu_decode_nice`,
`hybrid_extra_mb`; `forebay.tune` sweeps them,
[Tuning](../concepts/tuning.md)), not in the pipeline.

Without a GPU (`to_numpy()`, `to_torch("cpu")`, no `to_*()` call; [Outputs](../getting-started/outputs.md))
the CPU decode threads also convert each frame to RGB and resize it, with the GPU kernel's maths (bilinear at
pixel centres, chroma at its own resolution, the stream's BT.601 / 709 / 2020 matrix, crops, `fit` and `pad`),
straight into the host batch: at most one level from the GPU path, on a few pixels. The conversion is
vectorised (AVX2 where the CPU has it; 7,400 frames/s per thread from 320p 4:2:0 to 224²), so decoding
dominates: K400 val (320p, 16 frames at 224², batch 8) runs at about 495 clips/s on a 6-core Ryzen 5
3600 with its 12 threads. Several video columns,
`offsets=`, units, buckets and the clip's audio work as on a GPU. `NVDEC`, `HYBRID` and the GPU decoded pool
(`forebay.tuning.Video(gpu_pool_mb=)`) need a GPU and raise there.

### The bare decoder and `VideoOutput`

[`forebay.VideoOutput`][forebay.options.VideoOutput] is the layout of the standalone decoder
`forebay.VideoDecoder`, which decodes an elementary stream outside any pipeline (a custom streaming input, a
test, a codec check). The pipeline's `video` lane always produces RGB `[T, 3, H, W]`.

```python
--8<-- "snippets/video_decoder.py"
```

```text
RGB        size=None: 64 frames, first (128, 128, 3) torch.uint8 on cuda:0
RGB        size=(64, 32): 64 frames, first (32, 64, 3) torch.uint8 on cuda:0
RGB_PLANAR size=None: 64 frames, first (3, 128, 128) torch.uint8 on cuda:0
NV12       size=None: 64 frames, first (192, 128) torch.uint8 on cuda:0
```

`RGB` is `[H, W, 3]`, `RGB_PLANAR` `[3, H, W]`, `NV12` the decoder's native layout (a luma plane and
interleaved chroma, `[1.5 H, W]`; no colour conversion, no resize). Each frame is a GPU tensor consumed
once through `__dlpack__`. It takes H.264 and HEVC (`forebay.Codec.H264`, `forebay.Codec.HEVC`) in Annex-B form.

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
unit boxes   [[0.0, 0.0, 64.0, 64.0], [64.0, 64.0, 64.0, 64.0]]
```

- **No crop** (default): the whole frame, resized to `size` with `fit=forebay.Fit.SQUASH` (stretched).
  `fit=forebay.Fit.CONTAIN` keeps the aspect ratio and pads (letterbox / pillarbox) with `pad` (default
  black; a grey value or `(r, g, b)`). The `crop` the batch reports is then the whole padded region in
  source pixels, `[-32, 0, 192, 128]` for a square frame in a 64 x 96 output.
- **A box per video**: `crop=[(x0, y0, x1, y1), ...]`, one per video row, in source pixels.
- **A box per unit**: `crop=forebay.VideoCrop.UNITS` uses the box of each [`UnitTable`][forebay.UnitTable]
  unit (a face track, an object, a multi-view crop).
- **Jitter**: `crop_jitter=(size, shift)` perturbs the box by fractions of its size, from the planner's
  keys. A box is first expanded to the output aspect ratio. Boxes reaching past the frame are padded with
  `pad` (default: the nearest edge pixel).

The crop and the resize happen in the colour-conversion pass, so only the pixels you keep are converted
(NVDEC still decodes whole frames: the codec has no partial decode). A crop saves conversion work, not
decode. To save decode, cut each track into its own small cropped video and bake that: in `faces_star`
the per-track videos hold the face box x 1.2 at 308², about 13% of the source pixels, and run at 1,674
clips/s against 334/s for hybrid decode of the original (`zoo/README.md`).

### Several sizes: buckets

`size=[(H, W), (H, W), ...]` (or `(frames, H, W)`) makes the batch shape bucketed: every video goes to
the shape nearest its aspect ratio (or to the bucket you give with `buckets=`, one index per video), and
every batch holds one shape.

```python
--8<-- "snippets/video_sizes.py"
```

```text
0 (3, 4, 3, 96, 96) bucket 0 rows [0, 2, 4]
1 (3, 4, 3, 64, 128) bucket 1 rows [1, 3, 5]
0 (3, 8, 3, 96, 96)
1 (3, 4, 3, 64, 128)
```

The square videos (even rows) go to the 96 x 96 bucket and the 192 x 96 ones to 64 x 128. Batches are
full per bucket, so a bucket that fills slowly delays its batches; plan batches per bucket with
[`plan_view`](plan-view.md) (`batches_per_bucket`). Buckets cannot be combined with several video
columns.

## GOP: the biggest lever for random access

A video is stored as groups of pictures: a keyframe, then frames that need it. To show frame 17 the
decoder starts at the keyframe before it and decodes everything in between (the lead-in). With a
keyframe every 2 s (what many encoders produce) a clip of 0.5 s decodes about twice the frames it shows.

Three levers, each shown by the plan view's `decoded_per_shown`:

1. `align=forebay.Align.KEYFRAME`: clips start on keyframes. No lead-in; but starts fall on the GOP grid
   (one per GOP per video).
2. A shorter GOP at encode time: the lead-in shrinks; the file grows.
3. Both.

[`forebay.Video`][forebay.Video] is a transcode spec for [`forebay.bake`][forebay.bake] (H.264 with a keyframe
every `gop` seconds, optionally a smaller `short_side`);
[`forebay.choose_gop`][forebay.choose_gop] picks the GOP by measurement, not by model: it re-encodes a sample
of your videos at every candidate GOP and plans your pipeline's own clips over each, counting decoded
frames exactly from the media. The cheapest decode within `budget` (1.3 by default) times the smallest
re-encode's bytes wins; ties go to the longer GOP.

```python
--8<-- "snippets/video_gop.py"
```

```text
source, GOP 2 s, RANDOM  : 2.05 frames decoded per frame shown
source, GOP 2 s, KEYFRAME: 1.16 frames decoded per frame shown
GOP selection: 4 videos re-encoded per candidate, 80 planned clips each
  gop      bytes/s   x smallest  decoded/clip  decoded/shown  NVDEC ms/clip  starts/s
  source        23 kB     0.92x         17.4          2.18          2.64      0.50
  0.25 s        36 kB     1.44x          9.4          1.17          1.42      4.00
  0.5 s         29 kB     1.19x         10.8          1.35          1.63      2.00  <- chosen
  1 s           26 kB     1.06x         12.9          1.61          1.95      1.00
  2 s           25 kB     1.00x         17.4          2.18          2.63      0.50
  chosen: the cheapest decode within 1.3x the smallest re-encode's bytes
baked,  GOP 0.5 s, RANDOM  : 1.34 frames decoded per frame shown
baked,  GOP 0.5 s, KEYFRAME: 1.0 frames decoded per frame shown
```

What to read: the toy source has a 2 s GOP, so random starts decode 2.05 frames per frame shown;
re-encoding at 0.5 s costs 19% more bytes and brings it to 1.34 (1.0 with keyframe-aligned starts, where
no frame is wasted). `starts/s` is the number of distinct keyframe starts per second of video: it is
what `align=KEYFRAME` can choose from, so a 2 s GOP gives a 4 s video only two start points. For
keyframe-aligned pipelines `forebay.Video(min_starts_per_s=)` (default 1.0 there) keeps `choose_gop` from
choosing a GOP that makes starts too coarse. The bytes column is for tiny 128 x 128 toy clips; real
numbers depend on the content (`explain` quotes +33% bytes for a 0.5 s GOP on K400 at 320p, CRF 20).

`forebay.bake(src, out, transcode={"media": forebay.Video(gop=forebay.Gop.AUTO, pipeline=pipe)})` runs the choice and
the re-encode in one go; `gop=forebay.Gop.PER_VIDEO` chooses one GOP per video under the same byte budget.
[Baking](../concepts/bake.md) covers the rest of `bake` (ordering, resume, verification). To re-encode
on the way into a Lance dataset instead: `python -m forebay.tools.ingest_lance OUT DIR --gop 0.5`
([Getting data in](ingest.md)).

## Folders of videos with no ingest

`forebay.Dataset("videos/", kind=forebay.SourceKind.FOLDER)` is a plain folder of video files, local or `s3://`,
labels from the first sub-directory. This is what the examples above use. There is no ingest step: the
first time a video is touched forebay runs `ffprobe` on it, builds its media index (keyframes, frame
timeline, byte offsets), and caches it in `~/.cache/forebay/index`. For an S3 object the whole file is
downloaded once for that. `explain()` reports the cost and what ingesting would save:

```text
source: folder (local): 8 videos in 8 objects, 0.8 MB; 8 units per epoch
...
4. Ingest the folder once into a Lance dataset (indexes built once, travel with the data)
   why: 8 videos were indexed on the fly with ffprobe (138 ms each, 1 s of process time); ...
```

(`pipe.explain()` on the toy folder, this machine.) What this costs: a first epoch that spends ffprobe
time per video (about 140 ms each here: a large bucket is not something to index on the fly); a
per-machine cache that is not shared; and no manifest, so `forebay.attributes(ds)` (the planner columns
`duration`, `fps`, `width`, ...) and `UnitTable.multiview`, which read it, fail on a folder source.
`Segments` and your own `UnitTable` work.

The alternative that keeps the files where they are is `index_files`, which writes the manifest and the
per-file media indexes next to the dataset once; `video_folder.py` above does it and prints the planner
columns it gets (`duration`, `fps`, `frames`, `width`, `height`, `video_codec`). For a packed dataset (and a re-encode)
use `ingest_lance`. [Getting data in](ingest.md) lists all of them.

## Units: what an epoch is made of

By default an epoch is one clip per video. [`Plan(units=)`][forebay.Plan] changes the items:

```python
--8<-- "snippets/video_units.py"
```

```text
videos   units [1, 7, 3, 5] rows [1, 7, 3, 5] starts [1.25, 2.46, 1.57, 0.62]
segments units [0, 1, 2, 3] rows [0, 0, 0, 1] starts [0.79, 2.53, 4.34, 0.67]
table    units [0, 1, 2] rows [3, 3, 5] starts [0.26, 2.53, 1.0]
multiview 36 units; batch rows [0, 0, 0, 0, 0, 0]
  video 1 (192 x 96): clip starts [0.75, 0.75, 0.75, 2.25, 2.25, 2.25] crop x0 [0, 96, 48, 0, 96, 48]
```

- **`None`**: one unit per video.
- **[`forebay.Segments(len, stride=None, min_tail=None)`][forebay.Segments]**: a unit of `len` seconds every
  `stride` seconds of every video, so long videos contribute more clips per epoch. A trailing remainder
  of at least `min_tail` seconds (default `len / 2`) gets a last unit ending at the video's end. The
  clip's start is drawn inside its unit.
- **[`forebay.UnitTable(video, start, end, box=None, clamp=None)`][forebay.UnitTable]**: your own units:
  scenes, events, captions, face tracks (`box` for `crop=forebay.VideoCrop.UNITS`), episodes (`clamp`, below).
- **[`forebay.Intervals`][forebay.Intervals] / [`forebay.Windows`][forebay.Windows]**: units from
  [annotations](annotations.md).
- **[`UnitTable.chunks(ds, frames, where=None)`][forebay.UnitTable.chunks]**: back-to-back chunks covering
  every frame of every video once ([below](#every-frame-of-every-video-evaluation)).
- **[`UnitTable.multiview(ds, clips, crops, frames, stride, short)`][forebay.UnitTable.multiview]**:
  test-time multi-view evaluation (mmaction2 `SampleFrames(test_mode)` + `ThreeCrop`): `clips` clips at
  the centres of equal parts of each video, each with `crops` square boxes (3: first, last, centre along
  the long side; 1: centre). Units run in video order and each is exactly one clip long (no slack to
  draw a start in), so `Plan(shuffle=forebay.Shuffle.NONE, batch=k * clips * crops)` puts the views of `k`
  videos in one batch and `batch["row"]` groups them. Clips past a video's end repeat the last frame
  (mmaction loops instead). `zoo/video_multiview` checks it against mmaction2: frame indices and crop
  boxes equal for 300 / 300 views, pixels within 1.3 levels (mean).

With units, `where=`, `weights=` and rules are over units; a unit has its video's attributes plus its
own columns. The batch key `unit` says which unit a clip came from.

### Every frame of every video: evaluation

Training draws random clips; evaluation often has to see every frame of every test video, in order,
exactly once (landmark tracking, per-frame detection, video VAEs).
[`UnitTable.chunks(ds, frames)`][forebay.UnitTable.chunks] cuts each video into back-to-back chunks of
`frames` frames from the frame counts and rates in the manifest, and three plan settings deliver them
whole: `shuffle=forebay.Shuffle.NONE` (video by video, chunk by chunk), `last=forebay.Last.PARTIAL` (the epoch ends
without wrapping round to the first video) and `.video(whole=True)` (every frame of the unit from its
start):

```python
--8<-- "snippets/video_chunks.py"
```

```text
26 chunks in 7 steps
video 0 frames 96 each once, in order: True
video 1 frames 64 each once, in order: True
video 2 frames 96 each once, in order: True
```

A video's last chunk is shorter; its missing frames repeat the last one and have `batch["frame"]` -1.
`batch["frame"]` is each frame's index in its video, so per-frame labels (landmarks, boxes) join on
`(batch["row"], batch["frame"])`. Chunk boundaries fall half a frame before each chunk's first frame, so
timestamps that drift by less than half a frame (rounding, NTSC rates such as 29.97) still give every
frame once. The training pipeline over the same dataset is the usual one (`units=forebay.Segments(...)`,
random clips); `where=` in `chunks` picks the evaluation videos.

### Decoded pools

Several units of the same video often show the same frames: the three crops of a multi-view clip, a
keyframe-aligned clip drawn again in an oversampled video. `forebay.Tuning(video=forebay.tuning.Video(gpu_pool_mb=...))` keeps a clip's
shown frames at full resolution in VRAM so later uses of those frames skip the decode.

```python
--8<-- "snippets/video_pool.py"
```

```text
no pool         frames decoded per shown 3.50, GETs per clip 1.00
gpu_pool_mb=64  frames decoded per shown 1.17, GETs per clip 0.33
same pixels: True
```

The pool is a loader knob, not part of the data spec: outputs never depend on it, and `plan_view`
models its hits (here the three crops of each clip decode once). Random starts do not repeat, so they do
not hit. In the zoo, the pool takes `video_multiview` from 112 to 307 views/s on the original files
(`zoo/README.md`; with hybrid decode on ingested files, 788/s). It is off by default (VRAM).

## Several video columns: cameras

A dataset with several video columns (one file per camera per row) gives one pipeline with one video
lane per column: call `.video(column=...)` once per column. The lanes share the plan: same units, same
clip starts, same draws, so the cameras stay synchronised.

```python
--8<-- "snippets/video_cameras.py"
```

```text
{'front': (2, 4, 3, 32, 32), 'label': (2,), 'front.frame': (2, 4), 'front.crop': (2, 4), 'side': (2, 4, 3, 48, 48), 'side.frame': (2, 4), 'side.crop': (2, 4)}
rows [3, 1] start [1.68, 1.34]
```

With two or more columns the batch keys are the column names (`front`, `front.frame`, `front.crop`); with
one column the key is `video` whatever the column is called. Columns have their own `size`, `frames`,
`crop`, but not `buckets`. The dataset is built by `index_table(..., files={"front": File(), "side":
File()})` (see `make_toy_video.py` above): every video file column is indexed in place. In the zoo,
`lerobot_pusht` and `av2_cbgs` use this.

## Offsets: deltas around an anchor

Robot policies and sequence models want "the image 0.1 s ago and now, the state 1 step ago and now,
the next 16 actions". LeRobot calls these `delta_timestamps`. forebay has two halves that share the
plan:

- `.video(offsets=[...])`: frames at these *seconds* from an anchor. A frame outside the unit's
  `clamp` span repeats the edge frame and shows `-1` in `batch["frame"]`.
- [`Pipeline.offsets(values, deltas, groups, key, out)`][forebay.Pipeline.offsets]: for non-video keys,
  gather `values[anchor + delta]` in *rows*, clamped to the anchor's group (an episode of contiguous rows),
  with a padding mask `<out>_is_pad`.

(The two are unrelated apart from the idea; one is in seconds on a video, the other in rows of an
array.) `key="unit"` makes the anchor the unit index; `key="row"` is for row datasets.

```python
--8<-- "snippets/video_offsets.py"
```

```text
units [0, 1, 2, 3] 
  frame [[-1, 8], [-1, 9], [8, 10], [9, 11]] 
  state [[0.0, 0.0], [0.0, 1.0], [0.0, 2.0], [1.0, 3.0]] 
  pad   [[True, False], [True, False], [False, False], [False, False]]
units [24, 25, 26, 27] 
  frame [[-1, 32], [-1, 33], [32, 34], [33, 35]] 
  state [[24.0, 24.0], [24.0, 25.0], [24.0, 26.0], [25.0, 27.0]] 
  pad   [[True, False], [True, False], [False, False], [False, False]]
```

Here one video holds two episodes (0.5-2.0 s and 2.0-3.5 s), the `UnitTable` has one unit per frame
(`clamp` = its episode's span), and the state array has one row per unit. At the start of episode 1
(units 24-27) the frame 0.125 s earlier would belong to episode 0: it is `-1`, and so is the state row
before it, which is clamped to unit 24 and marked in `state_is_pad`. This is the whole of
`zoo/lerobot_pusht`: a 206-episode AV1 mp4, `.video(frames=2, offsets=(-0.1, 0))`, `.offsets(state,
(-1, 0))`, `.offsets(action, range(-1, 15))`, checked equal to LeRobot's batches (state, actions and
`*_is_pad` exactly; frames to 0.36 levels), 29,092 clips/s with CPU AV1 decode.

Note that a unit's window starts at its earliest offset, so build units as
`start = anchor + offsets[0]` (as the example does). `Pipeline.offsets` is a `.map` stage: Python, on the batch,
so the arrays live in host memory.

## Audio with the clip

`.audio()` after `.video()` adds the clip's own audio window, sample-accurate; see [Audio](audio.md).

## Limits

- NVDEC decodes whole frames, whatever the crop. Region-of-interest decode needs the
  [clips path](clips.md) (JPEG rows) or a re-encoded cropped video.
- The only GPU codecs are what NVDEC supports on your GPU (H.264, HEVC; AV1 from Ampere on, per the
  zoo notes); others fall back to `decode=forebay.VideoDecode.CPU`.
- A folder source has no manifest: no `forebay.attributes`, no `UnitTable.multiview`; index it for those.
- Clip starts on keyframes (`align=KEYFRAME`) are as coarse as the GOP; check `starts_per_s`.
- A batch is one shape unless you use bucketed `size=`; several video columns cannot use buckets.
