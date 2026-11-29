# Baking

A dataset is stored the way it was collected: full-resolution files in whatever codec they came in, in
an order that has nothing to do with how training reads them. **Baking** rewrites it once, in the
order, resolution and codec a given pipeline reads it. Training then reads fewer, larger,
cheaper-to-decode pieces. Use it when [`Pipeline.explain`][forebay.Pipeline.explain] says the loader
is bound by JPEG / PNG decode or by the number of reads (see [Explain and check](explain.md)), and the
pipeline is not going to change much.

A baked dataset is an ordinary forebay dataset: `fb.Dataset("out/")` opens it, and every lane reads it.
Baking is optional; every other page of this site works on the data as it is.

## The smallest bake

[`fb.bake_for`][forebay.bake_for] bakes the pipeline's own dataset for that pipeline and returns a
[`BakeReport`][forebay.bake.BakeReport]. `report.pipeline` is the same pipeline reading the bake.

```python
--8<-- "snippets/bake_for.py"
```

```text
['image: jpeg q95 short side <= 320 (random crops: short side 320)']
bake: 256 rows x ['image']: 256 blob references -> 256 unique (1.00x shared); referenced 0.00 GiB, unique 0.00 GiB, written 0.00 GiB (1.32x of unique); transcoded {'image': 'jpeg q95 short side <= 320'}
  image: jpeg q95 short side <= 320 (random crops: short side 320)
  reads: block plan Window(reuse=1, pool_mb=32, block_mb=2): measured here: items 44589/s, blocks 51013/s; 0.004 GETs per sample, label diversity 1.000 of i.i.d. (the order changes; each sample still once per epoch)
verify image: 8 rows, psnr: ok, PSNR mean 55.2 dB min 54.4
source 1.5 MB -> baked 2.0 MB
in place    256 GETs  1.54 MB
baked         1 GETs  2.03 MB
0 (64, 3, 224, 224) torch.uint8 (64,)
1 (64, 3, 224, 224) torch.uint8 (64,)
```

What happened:

- [`fb.plan_bake`][forebay.plan_bake] chose the transcode for the image column: the pipeline crops
  randomly, so images are kept at a short side of 320 for a 224 output (1.43x headroom for the crop).
- The rows were written into `data/baked/blobs.lance` in the order the pipeline's epoch 0 reads them,
  so the baked dataset's reads are contiguous. The same epoch is 256 GETs (one per file) in place and
  one read of the baked file; the numbers come from `plan_view`, which does no IO
  ([Querying the plan](../guides/plan-view.md)). This toy set is small, so it is 1.5 MB against 2.0 MB;
  the point is the request count.
- `verify=8` decoded eight sampled rows from the source and the bake and compared them (PSNR for a lossy
  transcode, exact pixels for a lossless one).
- Reading blocks rather than single items is a read plan the bake chose and measured
  (`items` 44,589/s, `blocks` 51,013/s on this machine). It changes the order inside a window; each sample
  is still seen once per epoch.

The bake is `OUT/blobs.lance` (every unique blob once, in read order, a row's columns side by side) plus
`OUT/_forebay`, the manifest: the rows in the new order, their scalar columns and kinds, and
`source_row`. `out` may be a local directory or an `s3://` prefix (`endpoint=`).

## What bake_for chooses

[`fb.plan_bake`][forebay.plan_bake] returns `(specs, lane, notes)` without writing anything: the
transcode per column, the lane settings that change when reading the bake, and why.

| Source pipeline | What the bake stores |
|---|---|
| Random crops (`RANDOM_RESIZED`, the default) | image at short side `max(256, 1.43 x output)` rounded to 32, so crops still have pixels to choose from |
| Deterministic resize (`Crop.CENTER` with `crop_resize`, `Crop.NONE`) | image at exactly the size the lane would resize it to, so the baked lane copies pixels 1:1 (a geometry, below) |
| Short-edge resizes (`Crop.SHORT_EDGE`: detection) | short side the largest the lane can ask for, long side capped |
| Video | H.264, short side = output (x1.43 with crop jitter), keyframe interval measured for the clips |

Codec: FBZC (lossless, decoded on the GPU with nvCOMP) when the source is lossless, so the pixels do not
change. For a lossy source, `bake_for` bakes a sample both ways and runs the pipeline on each
(`choose_codec`): which of GPU FBZC and CPU / GPU JPEG is faster depends on the GPU, the cores and the
image sizes. On the 8 GB RTX 2060 SUPER with 12 cores, ImageNet random crops ran 11.9k/s from JPEG and
6.3k/s from FBZC. On the toy set above FBZC was 58 KB per row against JPEG's 8 KB and slower, so JPEG
won. Name the codec (`codec=fb.Codec.JPEG`) to skip the measurement, which takes about half a minute
there. FBZC's frame size (`chunk_kb`) is measured on the GPU too unless `frames=` is given.

`store=fb.BakeStore.OUTPUT` instead stores a deterministic image lane's exact output tensors (raw
`uint8 [3, H, W]`), which the tensor lane reads at PCIe bandwidth with no decode, at about 2.5x the
bytes of compact FBZC. It only works for pipelines without random crops.

## Writing the bake yourself

`bake_for` is `plan_bake` plus [`fb.bake`][forebay.bake] with the pipeline as the order. Call `fb.bake`
for anything else: another order, other columns, or transcodes you choose.

```python
--8<-- "snippets/bake_explicit.py"
```

```text
bake: 256 rows x ['image']: 256 blob references -> 256 unique (1.00x shared); referenced 0.00 GiB, unique 0.00 GiB; transcoded {'image': 'jpeg q90 short side <= 128'}
bake: 256 rows x ['image']: 256 blob references -> 256 unique (1.00x shared); referenced 0.00 GiB, unique 0.00 GiB, written 0.00 GiB (0.45x of unique); transcoded {'image': 'jpeg q90 short side <= 128'}
verify image: 8 rows, psnr: ok, PSNR mean 48.0 dB min 47.2
256 rows; 670 KiB written
['image: jpeg q95 as the lane resizes (ShortSide)']
ShortSide(short=256, out=(224, 224))
```

`dry_run=True` returns the cost report (rows, unique blobs, bytes against the source, duplication) and
writes nothing; the first report above is a dry run. Columns not in `transcode` are copied byte for
byte. A blob shared by several rows (a Sintel frame used by two pairs) is stored once.

### Order

`order=` decides which rows sit next to each other, so which rows one ranged read brings:

| `order=` | Rows are written |
|---|---|
| [`fb.BakeOrder.STORAGE`][forebay.options.BakeOrder] | in the dataset's order |
| an attribute name (`"class"`, `"scene"`) | grouped by that attribute (sorted by its value, ties in dataset order) |
| a permutation of the row indices | in that order |
| a `Pipeline` | in its epoch-0 first-use order, then rows the epoch never uses |

`fb.BakeOrder.PLAN` is not a value to pass: give the pipeline itself. Baking in a pipeline's plan order
turns its shuffled epoch into long sequential reads; that is what the 256 to 1 GETs above are, and why
the zoo bakes are measured in 0.02 to 0.04 GETs per sample on object storage
([Performance](../performance/index.md)). The cost: the baked dataset is in a different order, so
`batch["row"]` are the baked rows. [`fb.source_rows`][forebay.source_rows] maps them back to the original
rows, for side tables (boxes, landmarks) keyed by the original index.

### Image transcodes

[`fb.Image`][forebay.Image] scales each image (area interpolation; masks nearest) so the short side is at
most `short_side` and the long side at most `max_side`, never upscaling, then encodes it.

| Field | Meaning |
|---|---|
| `codec` | `fb.Codec.JPEG` (lossy), `PNG` or `FBZC` (lossless; masks: PNG only), `RAW` (a lane's output tensor; needs `geometry`) |
| `short_side`, `max_side` | size caps; `None` for none |
| `quality` | JPEG quality (default 90) |
| `chunk_kb` | FBZC: bytes per independent zstd frame; smaller gives the GPU decompressor more parallelism, larger compresses slightly better |
| `geometry` | do a deterministic lane's resize at bake time (below) |
| `workers` | transcode threads |

A **geometry** says how a deterministic lane resizes, so the bake stores each image at the size the lane
would produce and the lane then copies pixels. The classes live in `forebay.bake` (they are not on the
top-level `fb` namespace; `fb.bake` is the function):

| Geometry | The lane's resize |
|---|---|
| `Letterbox(resize, out)` | fit inside `resize` keeping aspect, centre on a black `out` canvas |
| `ShortSide(short, out)` | short side to `short`, then the centre `out` crop |
| `Squash(resize, out)` | resize to exactly `resize` (aspect not kept), then the centre `out` crop |
| `Whole(out)` | the whole image resized to `out`, no crop |

Stored sizes take the parity of `out`, so centring offsets are whole pixels. `plan_bake` derives the
geometry from the pipeline; you rarely write one.

### Video transcodes

[`fb.Video`][forebay.Video] re-encodes H.264 with a keyframe every `gop` seconds and rebuilds the media
index. A short GOP cuts decode (a random clip start decodes from the keyframe before it) and costs bytes
(more intra frames), and the balance depends on the clips, so it is measured:
`gop=fb.Gop.AUTO` re-encodes a sample of videos at each candidate GOP, plans the pipeline's clips over
each with exact decoded-frame counts, and takes the cheapest decode whose bytes stay within `budget`
(1.3x) of the smallest. `fb.Gop.PER_VIDEO` chooses one per video; seconds, or `{source row: seconds}`,
fix it. [`fb.choose_gop`][forebay.choose_gop] shows the table without baking. The encoder is libx264
(`preset`, `crf`), which runs in the `ffmpeg` program because libx264 is GPL, or NVENC (`fb.Encoder.NVENC`),
which runs in-process on the GPU. Both put keyframes on the same time grid: the first frame at or after each
multiple of the GOP.

```python
--8<-- "snippets/bake_video.py"
```

```text
bake: 8 rows x ['video', 'video_index']: 16 blob references -> 16 unique (1.00x shared); referenced 0.00 GiB, unique 0.00 GiB, written 0.00 GiB (1.28x of unique); transcoded {'video': 'h264 gop 0.5 s (x264)'}
verify video: 4 rows, psnr: ok, PSNR mean 37.3 dB min 35.7
(4, 8, 3, 64, 64) [1, 0, 1, 0]
```

## Pointing training at the bake

- From `bake_for`: use `report.pipeline`. It is your pipeline over the baked dataset with the lanes switched
  as `plan_bake` said (images decoded as FBZC when baked so). Everything after (`.augment`, `.map`,
  `.to_torch`, `tuned`) carries over.
- In a later run, do not bake again. `forebay.bake.baked_pipeline(pipe, "out/")` rebuilds that pipeline
  from the bake on disk (the zoo's `bench.py` does this when `out/_forebay` exists). Re-running `bake_for`
  or `bake` with the same inputs resumes an interrupted bake from its last commit (`commit_blobs`).
- From `fb.bake`: open it and build the pipeline yourself, naming what changed:
  `fb.Pipeline(fb.Plan(fb.Dataset("out/"), ...)).image(column="img1", format=fb.ImageFormat.FBZC)`.
  Only FBZC needs `format=`; JPEG and PNG are detected.

## When it pays

The zoo measures every entry three ways (zoo `bench.py`, one RTX 2060 SUPER, 12 cores): the framework's
own loader, forebay on the data as-is, and forebay baked with `bake_for` and tuned with
[`fb.tune`](tuning.md). Samples per second, from [Performance](../performance/index.md):

| Entry | Forebay as-is | Baked + tuned | What the bake did |
|---|---|---|---|
| clip_wds (COCO, B 256) | 3,315 | 11,392 | JPEG decode was the limit |
| metric_learning (ImageNet-500) | 12,635 | 19,623 | JPEG decode was the limit |
| image_cls_timm (ImageNet-500, RandAugment) | 11,228 | 17,772 | JPEG decode was the limit |
| sd_kohya (COCO + LVIS tags) | 2,582 | 5,334 | JPEG at 736 |
| detection_lvis | 2,791 | 3,862 | JPEG at 800 / 1333 |
| detection_yolo (imgsz 640) | 2,890 | 4,179 | FBZC at 640, GPU decode |
| flow_raft (Sintel + flow, B 6) | 640 | 1,110 | PNG to FBZC |
| ava256 (8 cameras, B 16) | 299 | 1,162 | AVIF to JPEG |
| faces_star (300VW, 8 x 256^2 clips) | 146 NVDEC, 334 hybrid | 1,674 | per-track cropped videos |
| landmarks_rwsa | 10,362 | 13,962 | tuned only: boxes are in source pixels, so no bake |
| asr_lhotse | 2,477 | 2,613 | tuned only |
| lerobot_pusht | 29,092 | 29,021 | tuned only; `fb.tune` kept the defaults |

The combined column cannot say how much is the bake and how much the tuning; the zoo READMEs have the
per-step numbers. The pattern in the table: it pays where the loader is CPU-bound on decode of large
images (JPEG at training resolution decodes faster than the original, and FBZC moves the decode to the
GPU), and where reads are many and small. It does not where decode is already cheap or the data is read
whole anyway (the tuned-only rows), or where the lane needs source-resolution pixels.

## What it costs

- **Disk and time.** The baked copy is written next to the original and holds the transcoded blobs
  (`report.out_bytes`). `dry_run=True` reports rows, unique blobs and the source's bytes before you
  commit, but does not estimate the output size. Time is the transcodes on a worker pool plus, for
  `bake_for`, measuring the codec, the FBZC frame size and the read plan on samples of the data (about
  half a minute on the toy set; each is skipped if you name the value). Lossless FBZC is larger than
  JPEG (58 KB against 8 KB per row on the toy set); `store=OUTPUT` is about 2.5x compact FBZC. For
  in-memory speed the baked data should fit the page cache; `bake_for` prints whether the codec's size
  does.
- **Fixed to the pipeline.** Random crops need headroom, so a bake made for 224 outputs is not the dataset
  for 384. Rebake when the resolution or crop mode changes. Transcoded images are a new encode: lossy JPEG
  loses pixels (`verify` reports the PSNR; the toy bake above is 55 dB), lossless FBZC / PNG does not.
- **Row order changes.** Rows follow the pipeline's epoch-0 read order: use `fb.source_rows` for tables
  keyed by the original row.
- **Not for every column.** Columns not in `transcode` are copied as they are; a lane that reads
  source-resolution pixels (landmark boxes in source pixels) is better left in place.

## Limits

- The image lanes and the video lane are baked.
- `fb.Video(...)` with `verify` compares frames at a PSNR floor of 30 dB; rescaled high-frequency test
  patterns fail it though the encode is fine.

Reference: [`fb.bake`][forebay.bake], [`fb.bake_for`][forebay.bake_for], [`fb.plan_bake`][forebay.plan_bake],
[`fb.Image`][forebay.Image], [`fb.Video`][forebay.Video], [`BakeReport`][forebay.bake.BakeReport].
