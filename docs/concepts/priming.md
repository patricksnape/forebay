# Priming

[Indexing](manifest.md) a folder of JPEGs tells Forebay where each image is.
It still takes 256 separate requests to read 256 files from an object store.
What if you could store the images in the order your pipeline reads them?

*Priming* writes a separate copy of the dataset. It groups samples that the
pipeline reads together and can also resize or re-encode them. The original
files stay in place. You can open the copy like any other Forebay dataset
with `forebay.Dataset("out/")`.

Start with your original files. If [`pipe.explain()`](explain.md) shows
that small reads or image decoding slow down training, priming can save
time on every epoch. The longer you expect to use the same pipeline, the
easier it is to recover the time spent making the copy.

## Priming in one call

This example uses the [tutorial images](../getting-started/first-pipeline.md).
[`prime_for`][forebay.priming.prime_for] returns a [`PrimeReport`][forebay.priming.PrimeReport].
Use `report.pipeline` to read the new copy.

```python
--8<-- "snippets/prime_for.py"
```

```text
--8<-- "snippets/output/prime_for.txt"
```

Look at the lines labelled `in place` and `primed`. The original files take
256 requests to read. The new copy takes one request, even though it’s larger
(2.2 MB compared with 1.5 MB). The counts come from
[`pipe.view()`](../guides/plan-view.md).

How did Forebay prepare this copy?

1. [`plan_prime`][forebay.priming.plan_prime] chose a maximum short side of
   320 pixels, leaving room for random crops of 224 pixels.
2. `prime_for` wrote the images to Arrow files under `data/primed/data/` in
   the order the pipeline reads them in epoch 0.
3. With `verify=8`, Forebay decoded eight images from both datasets and
   [compared them](#checking-a-prime). If verification fails, Forebay
   doesn’t publish the new version.
4. Forebay compared reading individual images with reading blocks.
   In this run, blocks were slightly faster. Mixing the images within a
   window changes their order but still uses every image once per epoch.

The primed dataset has two parts:

- `OUT/data/` holds the media as Arrow IPC files, rows in read order, in row groups sized to the plan's read
  unit. Each record batch is one group, and each column of a batch is one contiguous range. A value that
  several rows use is stored once, at its first use.
- `OUT/_forebay` is the manifest: the rows in their new order, where their media are, their scalar columns
  and kinds, and `source_row`.

The output may be a local directory or an `s3://` prefix, with `endpoint=` for the store.

## When it pays

Each zoo entry's `bench.py` compares three ways of loading its data, on an A100-SXM4-80GB with 16 CPU cores: the
framework's own loader, Forebay on the data as it is, and Forebay on data primed with `prime_for` and tuned with
[`forebay.tune`](tuning.md). The table gives samples per second, from [Performance](../performance/index.md).

| Entry | Forebay as-is | Primed + tuned | What the primed dataset did |
|---|---|---|---|
| clip_wds (COCO, B 256) | 7,419 | 23,300 | JPEG at training resolution: the GPU became the limit |
| metric_learning (ImageNet-500) | 28,986 | 33,014 | JPEG at training resolution; still CPU-bound |
| image_cls_timm (ImageNet-500, RandAugment) | 15,102 | 29,179 | JPEG at training resolution |
| sd_kohya (COCO + LVIS tags) | 5,635 | 6,369 | JPEG at 736 |
| detection_lvis | 7,532 | 9,740 | JPEG at 800 / 1333: COCO images are mostly smaller, so less to gain; the cores (CPU JPEG) bind both |
| detection_yolo (imgsz 640) | 2,363 | 6,266 | FBZC at 640, GPU decode: the GPU became the limit |
| flow_raft (Sintel + flow, B 6) | 1,200 | 1,612 | PNG to FBZC: the GPU became the limit |
| ava256 (8 cameras, B 16) | 698 | 2,802 | AVIF to JPEG |
| faces_star (300VW, 8 x 256^2 clips) | 411 NVDEC, 693 hybrid | 2,322 | per-track cropped videos |
| landmarks_rwsa | 19,107 | 20,933 | tuned only: boxes are in source pixels, so no prime |
| asr_lhotse | 5,722 | 6,479 | tuned only |
| lerobot_pusht | 20,482 | 24,356 | tuned only |

The combined column does not split the gain between priming and tuning. Three entries also measure the primed
dataset with the default settings, in the same run:

| Entry | Forebay as-is | Primed | Primed + tuned | What tuning changed |
|---|---|---|---|---|
| image_cls_timm | 15,102 | 29,454 | 29,179 | `image.decode_chunk=1`: within run-to-run noise |
| clip_wds | 7,419 | 14,815 | 23,300 | `loader.threads=8`, `loader.lookahead=2`, 4 tokenizer workers: +57% |
| flow_raft | 1,200 | 1,633 | 1,612 | it kept the defaults |

So priming alone carried ImageNet classification, which nearly doubled, while CLIP needed tuning as well: once
its images decode cheaply, the text stage's tokenizer workers and the loader threads set its pace. Run
`forebay.tune` on the primed pipeline before judging a prime by its speed.

Priming pays where the loader is CPU-bound on decoding large images, because JPEG at training
resolution decodes faster than the original and FBZC moves the decode to the GPU. It also pays where reads
are many and small. It does not pay where decode is already cheap or the data is read whole anyway (the
tuned-only rows), or where the pipeline needs source-resolution pixels.

## What it costs

- **Disk and time.** The primed copy is written next to the original (`report.stored_bytes`, see
  [stored and payload bytes](#writing-the-primed-dataset-yourself)). A dry run reports rows, unique blobs, the
  source's bytes and the estimated output size, `estimated_stored_bytes`. The time is the transcodes on a worker pool.
  For `prime_for`, it also includes measuring the codec, the FBZC frame size and the read plan on samples of
  the data, which took about half a minute on the toy set. Each measurement is skipped if you give its value
  yourself. Lossless FBZC is larger than JPEG, 58 KB against 8 KB per row on the toy set, and storing output
  tensors takes about 2.5x compact FBZC. For in-memory speed the primed data should fit in the page cache,
  and `prime_for` prints whether the chosen codec's size does.
- **Fixed to the pipeline.** Random crops need headroom, so a primed dataset made for 224 outputs is not the
  dataset for 384. Prime again when the resolution or crop mode changes. A transcode is a new encode: lossy
  JPEG loses some pixel detail, and `verify` reports the PSNR (50.2 dB mean for the toy prime above).
  Lossless FBZC and PNG lose nothing in the codec. A resize done at priming is area averaging, which matches
  the pipeline only when its transforms use `AREA` too.
- **Row order changes.** Rows follow the pipeline's epoch-0 read order. Use `forebay.source_rows` for
  tables keyed by the original row.
- **Not for every column.** Columns that are not transcoded are copied as they are. A pipeline that reads
  source-resolution pixels in a `.map` function, such as landmark boxes given in source pixels, is better left
  in place. Sources that belong to an image (`belongs_to=`) move with it.

## What prime_for chooses

[`forebay.priming.plan_prime`][forebay.priming.plan_prime] returns `(specs, engine, notes)` without writing anything: the
transcode for each column, the source settings that change when reading the primed dataset, and the reasons.

| Source pipeline | What the primed dataset stores |
|---|---|
| Random crops (`RandomResizedCrop`) | the image at short side `max(256, 1.43 x output)`, rounded to 32, so crops still have pixels to choose from |
| Deterministic resize (`Resize`, then `CenterCrop` or not) | the image at exactly the size the decoder would resize it to, resized by area averaging, so the primed pipeline copies pixels 1:1 (a geometry, below) |
| Short-edge resizes (`ResizeShortestEdge`, for detection) | the largest short side the decoder can ask for, with the long side capped |
| The images of conversations | each image at the size its processor resizes it to, so that it is only decoded and cut into patches |
| Masks and depth maps | copied, or resized with their image to the nearest stored value, as PNG |
| Points and boxes of an image (`belongs_to=`) | moved with the image's resize, if they are stored as float32 arrays |
| An image with other followers, such as camera matrices or boxes in a column of the table | the image at its own size, so that they stay right |
| Crops at a [`Point`][forebay.Point] | the image at its own size |
| Video | H.264 with the short side each video's region needs at its output size (its crop box, else the whole frame; x1.43 with crop jitter or unit boxes), never above the source, and a keyframe interval measured for the clips |

The codec never makes a lossless source lossy unless you ask:

- For a lossless source, `prime_for` measures PNG against FBZC on a sample. Both preserve pixels.
  Without nvCOMP it uses PNG. `codec=forebay.Codec.JPEG` accepts lossy pixels.
- For a lossy source, `prime_for` primes a sample as JPEG and as FBZC and runs the pipeline on each. Without
  nvCOMP it uses JPEG.

- The images of conversations become JPEG if all of a sample are lossy, and PNG otherwise. The JPEGs have quality 95 and
  keep their colour at full resolution. An image that its processor enlarges by more than a quarter is copied as it is.

Which is faster depends on the GPU, the cores and the image sizes. On the 8 GB RTX 2060 SUPER with 12 cores,
ImageNet random crops ran at 11.9k/s from JPEG and 6.3k/s from FBZC. On the toy set above, FBZC was 58 KB per
row against JPEG's 8 KB and slower, so JPEG won. Naming the codec, as the snippet does, skips this
measurement, which takes about half a minute there. FBZC's frame size (`chunk_kb`) is also measured on the
GPU unless you give it with `frames=`.

`prime_for` primes only the media columns the pipeline reads. A row's columns sit side by side, so a column
the pipeline skips would otherwise sit between every row's bytes; it stays in the source instead. A `Tensor`
source under `Patches`, or a `forebay.Python` source that does not name its columns, primes every column. Pass `columns=` to choose them
yourself.

So rows that are adjacent in the plan are adjacent on disk, and a run of them is one byte range that covers
all of their media. A training batch takes one range per block of adjacent rows it draws from (with
[`forebay.Blocks`][forebay.Blocks], for example), and one per item when the plan reads items one by one.

[`forebay.options.PrimeStore.OUTPUT`][forebay.options.PrimeStore] instead stores a deterministic image pipeline's output
tensors as raw `uint8 [3, H, W]`. A `forebay.Tensor` source reads them at PCIe bandwidth with no decode, and they take
about 2.5x the bytes of compact FBZC. This works only for pipelines without random crops, and only for a sizing
transform with `interpolation=forebay.Interpolation.AREA`. Priming resizes by area averaging, and the
other filters give different pixels, so `prime_for` refuses them rather than store tensors the pipeline would not
make.

The resize matters for compact primes too. A deterministic pipeline reading a compact prime copies pixels that
priming resized by area averaging. With the default `BILINEAR` or with `BICUBIC`, those pixels differ
from what the pipeline makes from the source, most where the image has fine detail, and `verify` reports by how
much. With `AREA` and a lossless codec they are the same.

## Checking a prime

`verify=K` tells you, before you train, whether the primed data matches the source and by how much it
differs where it does not. It compares K sampled rows, and each comparison answers a different question:

| What is checked | Compared | It shows |
|---|---|---|
| copied column | the stored bytes with the source's bytes | the copy is exact |
| lossless transcode | the primed image's pixels with the source's pixels resized again by the priming transcoder | the codec lost nothing; it says nothing about the pipeline |
| lossy transcode | the same, by PSNR, with a floor of 30 dB | how much the codec lost |
| video | the first frames by PSNR, with a floor of 30 dB | how much the encode lost |
| `prime_for`, deterministic image pipelines | the pipeline's output tensors from the source pipeline with the primed pipeline's, row by row, on the training device, flips off | what training sees changed: `loader_max_abs` and `loader_mean_abs` on the 0-255 scale (`loader_psnr` for JPEG) |

The loader comparison must be byte-identical for `store=OUTPUT`, and for a lossless codec when the pipeline resizes
with `AREA`. A JPEG prime must keep 30 dB. Other configurations report their differences without failing.

A failed check raises [`forebay.errors.VerifyFailed`][forebay.errors.VerifyFailed], with the report in its
`report`, and training never sees the bad version:

- The byte and pixel checks run before the new version is published, so the output's previous version stays
  current.
- The loader comparison needs the published version. On failure that version is withdrawn, so the previous
  one is current again.

The new version's files are kept for inspection. Synthetic media, such as noise or `testsrc` patterns, can
fall under the 30 dB floor even when the encode is fine. Pass `verify=0` for those.

## Writing the primed dataset yourself

`prime_for` is `plan_prime` followed by [`forebay.prime`][forebay.prime], with the pipeline as the order. Call
`forebay.prime` for anything else: another order, other columns, or transcodes you choose.

```python
--8<-- "snippets/prime_explicit.py"
```

```text
prime: 256 rows x ['image']: 256 blob references -> 256 unique (1.00x shared); referenced 1.46 MiB, unique 1.46 MiB, estimated 664.27 KiB written, 667.82 KiB stored with framing; transcoded {'image': 'jpeg q90 short side <= 128'}
prime: 256 rows x ['image']: 256 blob references -> 256 unique (1.00x shared); referenced 1.46 MiB, unique 1.46 MiB, written 658.27 KiB (0.44x of unique), stored 661.81 KiB with framing; transcoded {'image': 'jpeg q90 short side <= 128'}
verify image: 8 rows, psnr: ok, PSNR mean 47.5 dB min 47.0
256 rows; 658 KiB written
["image: jpeg q95 as the engine resizes (ShortSide) (area resize: pixels differ slightly from the engine's bilinear; interpolation=forebay.Interpolation.AREA matches)"]
ShortSide(short=256, out=(224, 224))
```

The first report above is a dry run (`dry_run=True`): it writes nothing and returns the cost report, with
rows, unique blobs, bytes against the source, duplication, and the estimated output size. Copied columns are
counted exactly. A transcoded image column is estimated from a sample of 32 of its images, transcoded during the
dry run, and video at its source size. The row groups' and files' framing is computed exactly. Columns that are not transcoded are copied
byte for byte. A blob shared by several rows, such as a Sintel frame used by two pairs, is stored once.

The report gives two sizes. `report.out_bytes` is the payload: the blobs' bytes after transcodes.
`report.stored_bytes` is the media files' size on disk, which adds Arrow IPC framing: each row group carries
its column offsets, a validity bitmap where slots are null, and a record batch header, and each file a schema
and footer. The framing is small next to images and video, and large next to small values in small row
groups. For a one-column dataset of 256 distinct 128-byte values:

| Row group | Payload (`out_bytes`) | Stored (`stored_bytes`) |
|---|---|---|
| 1 row | 32,768 | 104,786 |
| 64 rows | 32,768 | 36,274 |

The row group is the layout, not the sampling unit: a reader fetches one item from a larger group by its
byte range.

### Shared values in the Arrow files

This matters only if you read the media files without Forebay. They are ordinary Arrow IPC files, which any
Arrow reader opens. A null slot does not mean a missing value: it means the row uses a value stored earlier,
possibly in another file, and the manifest records where. For example, rows 0 and 200 of a prime with
64-row groups share one image:

| Primed row | Its slot in the Arrow file | What a generic Arrow reader sees there | Where the manifest points |
|---|---|---|---|
| 0 | record batch 0, slot 0 | the image's bytes | that file, the bytes' offset and length |
| 200 | record batch 3, slot 8 | null | the same file, offset and length as row 0 |

Forebay reads each row through the manifest, so both rows get the image. A generic reader that wants the
logical values must do the same: read `_forebay`'s locations, or open the dataset with `forebay.Dataset`, rather
than take the Arrow columns as they are.

### Order

The order decides which rows sit next to each other, and so which rows one ranged read brings.

| `order=` | Rows are written |
|---|---|
| `None`, the default | in the dataset's order |
| [`forebay.priming.ByColumn("scene")`][forebay.priming.ByColumn] | grouped by that attribute, from its lowest value to its highest (numbers as numbers, strings as strings), with ties in dataset order and the rows without a value last |
| a permutation of the row indices | in that order |
| a `Pipeline` | in its plan's epoch-0 first-use order across all ranks, followed by the rows the epoch never uses; the same layout whichever rank primes |

Priming in a pipeline's plan order
turns its shuffled epoch into long sequential reads. That is where the drop from 256 GETs to 1 above comes
from, and why the zoo primes measure 0.02 to 0.04 GETs per sample on object storage
([Performance](../performance/index.md)).

After priming, `batch["row"]` indexes the primed dataset. If you keep an external table keyed by the
original row, use [`source_rows`][forebay.source_rows] to look up the source index before reading that table.

### Image transcodes

[`forebay.writer.Image`][forebay.writer.Image] scales each image so that the short side is at most `short_side` and the
long side at most `max_side`, then encodes it. It never upscales. Images are scaled with area interpolation,
and masks with nearest-neighbour.

| Field | Meaning |
|---|---|
| `codec` | `forebay.Codec.PNG` (lossless, the default), `FBZC` (lossless; masks are PNG only) or `JPEG` (lossy); `RAW`, a pipeline's output tensor, which needs `geometry` |
| `short_side`, `max_side` | size caps; `None` for no cap |
| `quality` | JPEG quality (default 90) |
| `chunk_kb` | FBZC bytes per independent zstd frame: smaller frames give the GPU decompressor more parallelism, larger ones compress slightly better |
| `geometry` | perform a deterministic pipeline's resize at priming time (below) |

A **geometry** says how a deterministic pipeline resizes. The primed dataset then stores each image at the size the
pipeline would produce, and the pipeline copies pixels. Import these classes from `forebay.priming`. The transcode threads are `forebay.prime(workers=)`.

| Geometry | The pipeline's resize |
|---|---|
| `Letterbox(resize, out)` | fit inside `resize`, keeping the aspect ratio, and centre on a black `out` canvas |
| `ShortSide(short, out)` | resize the short side to `short`, then take the centre `out` crop |
| `Squash(resize, out)` | resize to exactly `resize`, not keeping the aspect ratio, then take the centre `out` crop |
| `Whole(out)` | resize the whole image to `out`, with no crop |

Stored sizes take the parity of `out`, so centring offsets are whole pixels. `plan_prime` derives the
geometry from the pipeline, so you rarely write one.

### Video transcodes

[`forebay.writer.Video`][forebay.writer.Video] re-encodes H.264 with a keyframe every `gop` seconds and rebuilds the media
index. A random clip start decodes from the keyframe before it, so a short GOP cuts decode work. It also
adds bytes, because there are more intra frames. The balance depends on the clips, so Forebay measures it.

With `forebay.options.Gop.AUTO`, the primed dataset re-encodes a sample of videos at each candidate GOP and plans the
pipeline's clips over each one with exact decoded-frame counts. It takes the cheapest decode whose bytes
stay within the budget, 1.3x of the smallest. `forebay.options.Gop.PER_VIDEO` chooses a GOP for each video. A
number of seconds, or a `{source row: seconds}` mapping, fixes it.
[`forebay.gop.choose_gop`][forebay.gop.choose_gop] shows the table without priming.

The encoder is either libx264 or NVENC (`forebay.options.Encoder.NVENC`). libx264, with its preset and CRF, runs in
the `ffmpeg` program because libx264 is GPL. NVENC runs in-process on the GPU. Both put keyframes on the
same time grid: the first frame at or after each multiple of the GOP.

```python
--8<-- "snippets/prime_video.py"
```

```text
prime: 8 rows x ['video', 'video_index']: 16 blob references -> 16 unique (1.00x shared); referenced 826.24 KiB, unique 826.24 KiB, written 1.03 MiB (1.28x of unique), stored 1.04 MiB with framing; transcoded {'video': 'h264 gop 0.5 s (x264)'}
verify video: 4 rows, psnr: ok, PSNR mean 37.3 dB min 35.7
(4, 8, 3, 64, 64) [1, 0, 1, 0]
```

## Pointing training at the primed dataset

- After `prime_for`, use `report.pipeline`. It is your pipeline over the primed dataset, with the sources
  switched as `plan_prime` said; for example, images primed as FBZC are decoded as FBZC. It carries weights,
  bucket assignments and video unit references into the new row order, and if priming resized a video, it
  scales the source-pixel crop boxes to the new frame size. Everything after the sources carries over:
  `.transform`, `.map`, `.to_torch` and `tuned`. The [TalkVerse example](../examples/s2v_talkverse.md) uses all
  three video settings together.
- In a later run, do not prime again. [`forebay.priming.primed_pipeline(pipe, "out/")`][forebay.priming.primed_pipeline]
  rebuilds that pipeline from the primed dataset on disk; the zoo's `bench.py` does this when `out/_forebay` exists.
- After `forebay.prime`, open the primed dataset and build the pipeline yourself, naming what changed:
  `forebay.Pipeline(forebay.Plan(forebay.Dataset("out/"), ...), forebay.Image("img1", format=forebay.ImageFormat.FBZC))`.
  Only FBZC needs a format; JPEG and PNG are detected.

## On many machines

A large prime can be spread over a cluster. `prime` and `prime_for` run in three steps, which you can call
yourself:

```python
from forebay import priming

# the driver plans the prime
priming.shard(pipe, "s3://lake/primed", endpoint=E)
# the tasks that can run now
while todo := priming.pending("s3://lake/primed", endpoint=E):
    # any scheduler: Ray, Spark, a Slurm array
    ray.get([run.remote(s) for s in todo])
priming.commit("s3://lake/primed", endpoint=E)  # the driver writes the manifest
```

Here `run` is a remote function that calls `priming.run(s)` on a worker.

`shard` takes what `prime_for` takes (a pipeline) or what `prime` takes (a dataset and its options). It
saves the plan as Arrow tables under `_forebay/prime/` in the output: the row order, the unique blobs, the
transcodes and the shard boundaries, and for each task its own slice of them. So `run` and `commit` need nothing
but the output's location, and a worker reads only its task's rows, blobs and source objects, so its memory does
not grow with the dataset. A shard is a run of whole row groups holding about `file_mb` of source bytes, and it
writes one media file.

Failures are cheap to recover from:

- `run` is safe to retry, because a task always writes the same bytes, and a task that is already done is
  skipped. `pending` returns the tasks that can run now. `Shard.gpu` marks tasks that encode video with
  NVENC, which need a GPU machine.
- The plan records what it was made from: the source manifest's version, and each source object's size and
  identity (its ETag on an object store, its modification time on a local disk). A source that changed since
  the plan, even by a replacement of the same size, gets a new plan, and none of the old work is reused. A
  `run` on a local source and every `commit` check the objects again and refuse if they changed.
- `commit` publishes a complete version or nothing. It refuses until every shard is written, and checks each
  shard's media file against the size the shard wrote. A missing or truncated file fails the commit and
  removes that shard's completion record, so `pending` lists the shard again. The manifest, the label table
  and the annotation sets are written first, and the version's root last, so readers see the previous
  version until the new one is complete.

### One pass or two

With one pass, each shard reads its own blobs from the source, sorted by where they sit. That is fast when
the source is on local disks, or when the new order keeps neighbouring blobs together, as block shuffles do.
When the source is on an object store and the new order scatters its reads, each blob would be its own
request. Two passes avoid that:

1. Staging tasks (`Shard.stage`) each read a contiguous range of the source in storage order, transcode it,
   and write one staging file, divided into a section per destination shard.
2. Each shard reads its section of every staging file that holds its blobs: two ranged reads per file
   instead of one request per blob.

`pending` returns the staging tasks first and the shards once they are done, so the loop above runs one wave
or two. `passes=None`, the default, measures the source when it plans: five tiny reads give the store's latency and
one of 8 MiB its bandwidth. It chooses two passes when one pass's scattered reads would spend longer waiting
on that latency than two passes spend writing the staged data and reading it back. A local source is always
one pass. `commit` deletes the staging files.

Running `prime` or `prime_for` again with the same arguments resumes an interrupted prime the same way: the
plan is the same, so the tasks already done are skipped.

## Querying its labels

A primed dataset keeps its labels and annotations as a Parquet table in `labels/`, listed in its manifest's
`labels.arrow`. It has a `_row` column, the row number that plans and pipelines use, then one column
per attribute, with categories as their names and tags as lists of names.
[`Dataset.sql`][forebay.Dataset.sql] runs SQL over it as the `labels` table:

```python
primed = forebay.Dataset("out/")
primed.sql(
    "SELECT label, COUNT(*) AS n FROM labels GROUP BY label ORDER BY n DESC LIMIT 5"
)
```

The engine is DataFusion, whose SQL is close to PostgreSQL's. Any Parquet reader, such as DuckDB, Spark,
Trino, pandas or Polars, opens the same files. `Dataset.sql` works on datasets that are not primed too: it
builds the table from the manifest.

## Limits

- Only image and video columns are transcoded. Other columns the pipeline reads, such as audio, are reordered
  and copied byte for byte.
- The lossy checks use a PSNR floor of 30 dB, which rescaled high-frequency test patterns fail even when the
  encode is fine ([Checking a prime](#checking-a-prime)).

Reference: [`forebay.prime`][forebay.prime], [`forebay.priming.prime_for`][forebay.priming.prime_for], [`forebay.priming.plan_prime`][forebay.priming.plan_prime],
[`forebay.writer.Image`][forebay.writer.Image], [`forebay.writer.Video`][forebay.writer.Video], [`PrimeReport`][forebay.priming.PrimeReport].
