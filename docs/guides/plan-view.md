# Querying the plan

Which images will the first batch contain? Will every class appear? How many
requests would it take to read the files from an object store?

You can answer these questions on the CPU with [`plan.view()`][forebay.Plan.view].
It uses the index to work out what a run would read. If you have already chosen
your sources, [`pipe.view()`][forebay.Pipeline.view] also accounts for how the
pipeline combines reads and reuses decoded data.

## Preview the first two epochs

Start with the `data/ds` index from [Read your first batch](../getting-started/first-pipeline.md).
There are 256 images in four classes. At 32 images per batch, 16 steps cover
two complete epochs.

```python
--8<-- "snippets/planview_query.py:plan"
```

```text
first four rows: [243, 133, 160, 91]
samples: 512
```

The view has 512 entries because it lists each use of an image. To inspect a
later batch, pass its step number as `start`. For example, `plan.view(start=9, steps=1)`
shows the tenth batch.

## Tables and columns

A [`PlanView`][forebay.plan_view.PlanView] has two main tables. In `view.samples`,
each row describes one sample. In `view.steps`, each row describes one batch.
You can read the columns as NumPy arrays, call `view.to_pandas()` for two
DataFrames or query the tables with SQL.

### Count the images in each class

Use the `samples` table to count how often each label appears across both epochs.

```python
--8<-- "snippets/planview_query.py:count"
```

```text
0 128
1 128
2 128
3 128
```

Each class has 64 images, and the plan uses each image twice. All four labels
appear 128 times. Those totals tell you how often the plan uses each class.
To find out whether individual batches contain a mix of classes, look at
smaller groups of steps.

### How well a plan mixes

The first 64 files in `data/ds` all belong to the same class. Compare the first
two batches in storage order with the same two steps in a shuffled epoch.

```python
--8<-- "snippets/plan_view_diversity.py"
```

```text
forebay.Shuffle.NONE: first 2 steps miss 3 labels
  diversity min 0.25, median 0.25, most labels missing 3
forebay.Shuffle.GLOBAL: first 2 steps miss 0 labels
  diversity min 1.00, median 1.00, most labels missing 0
```

In storage order, the first two batches miss three classes. Shuffling brings
all four into those batches. `summary()["labels_missing"]` counts labels present
in the plan but absent from the steps you selected.

[`pipe.diversity()`][forebay.Pipeline.diversity] checks several groups of steps,
including one across an epoch boundary. It samples different ranks and accounts
for filters and weights. A diversity of 1 means the batches contain as many
distinct labels as you would expect from independent draws. A batch can contain
every label and still be dominated by one class. Use the [mixing check](plan-quality.md)
to see how much the counts vary.

To compare cameras or data sources, pass the column name as `by`. The default
is the column used by the batch rule, or the label if there is no grouping
column. `pipe.tradeoffs()` reports the median and lowest diversity for each
candidate plan.

### Compare the number of reads

Use `shuffle=` on a view to try another order without changing the plan.
Here `gets_per_sample` estimates how many GET requests an object store would
receive per image.

```python
--8<-- "snippets/planview_query.py:compare"
```

```text
global shuffle: 1.0
runs of eight: 1.0
```

Both orders cost one request per image. Each JPEG lives in a separate file, so
even eight consecutive rows need eight requests. With [packed data](../concepts/shuffle.md),
one request can fetch several images. Check both request counts and the mix
of labels before changing the shuffle.

## The ceiling and the estimate

Suppose a request takes 60 ms to return its first byte and you can make 32
requests at once. The following estimate assumes 1 GB/s of bandwidth and
ten threads that each take 0.4 ms to decode an image.

```python
--8<-- "snippets/planview_query.py:estimate"
```

```text
limiting stage: io
estimated samples/s: 532
```

Under these assumptions, reading the files limits the rate to about 532 images/s.
This is a prediction for the storage settings you supplied. The example
doesn't time the local disk.

[`view.estimate()`][forebay.plan_view.PlanView.estimate] models stages that can
overlap. The slowest stage limits throughput. Check `stage_samples_per_s` to
see how fast each stage could run on its own.

| Stage | What determines the estimate |
|---|---|
| Reading | Request count, concurrency, latency and bytes fetched |
| Decoding | The [work per sample](#decode-costs) and the available decoders |
| Transfer to the GPU | Tensor bytes and host-to-device bandwidth for tensor sources |
| Training | `step_ms`, or the measured step time if the view includes a ceiling |

To include your model, measure [`pipe.ceiling(train_step)`](../concepts/explain.md#the-ceiling)
on a cached batch. Pass the measured `step_ms` to `estimate`. Without a step
time, the estimate excludes training. Compare the prediction with
[`pipe.explain()`](../concepts/explain.md) after a run.

| Default settings | Latency | Bandwidth | Concurrent requests |
|---|---|---|---|
| Local files | 0.1 ms | 3 GB/s | 16 |
| Object storage | 25 ms | 1 GB/s | 64 |

### Save a view

To inspect the estimates later, save the view as Parquet files. Choose an
unused output directory for the example.

```python
--8<-- "snippets/planview_query.py:save"
```

Open the files with DuckDB, pandas or Polars. In addition to `samples` and
`steps`, `meta` contains one row of settings and summary values such as
`summary_gets_per_sample`. Passing `estimate` adds the per-step timings and
the model's settings and rates. In Forebay, `view.sql` uses DataFusion SQL.

### Compare estimates with measurements

A ResNet-18 run on a Ryzen 5 3600 with an RTX 2060 SUPER and 32 GB of RAM
used batches of 128 ImageNet validation images at 128 pixels. The S3-compatible
store was rustfs with 20 ms of added latency. All rates are in images per second.

| plan | ceiling | estimate | measured |
|---|---|---|---|
| global shuffle | 4,134 | 2,223 (IO-bound) | 2,335 |
| runs:64 | 4,124 | 4,124 (training-bound) | 3,951 |

With a global shuffle the loader waited for reads. Grouping 64 rows at a time
brought the measured rate close to the training ceiling.

## Decode costs

- **Images.** Use the time per sample from `explain()` for `decode_ms_per_sample`.
- **Audio.** Use `decode_ms_per_audio_second`. Decoding a short window can require
  decoding the whole file. Check `decoded_seconds` in the [audio table](#audio-forebayoptionsviewkindaudio).
- **Video.** Set `resolve=True` to look up clip starts, requests and decode work.
  Forebay reads the media indexes and samples up to `media_sample` clips
  (32 by default) to count frames. It estimates the remaining counts from
  those clips. `decoded_exact` marks the exact counts.

Use `forebay calibrate --videos FILE...` to measure NVDEC on your own videos.
Without calibration, Forebay uses a synthetic 720p reference. For K400 at 320p on
an RTX 2060 SUPER, calibration improved the prediction for random starts from 84
to 101 clips/s, compared with 111 measured. For keyframe-aligned starts it
predicted 112 clips/s, compared with 125 measured.

<a id="the-columns-of-each-engine"></a>

## The columns of each kind of sample

Each row of `samples` identifies the step, slot within the batch, position in the
stream and epoch. The other fields depend on [`view.kind`][forebay.options.ViewKind].
Use `steps` to see totals for the whole batch.

For packed data, one request can serve more than one step. Forebay divides that
request between steps in proportion to the bytes each one uses. Individual `gets`
values can be fractional. Add them to get the total number of requests.

### Image (`forebay.options.ViewKind.IMAGE`)

| samples | meaning |
|---|---|
| `unit`, `row` | the planned unit, and the first dataset row it reads |
| `rows` | the rows read, including all frames of an image clip |
| `label`, `bytes` | the label and the bytes read |
| `copy` | in a window plan, which use of the row this is within the epoch |

| steps | meaning |
|---|---|
| `samples`, `reads`, `bytes`, `gets` | the step's samples, reads, bytes and GET requests |
| `merge_group` | the first step of the merge group whose GET requests also carry this step's reads |
| `fetched` | bytes fetched, including gaps between merged reads. A window plan counts block reads at the first step of a window. |
| `window`, `well_formed` | the window, and whether the batch satisfies the plan's rule |

### Audio (`forebay.options.ViewKind.AUDIO`)

| samples | meaning |
|---|---|
| `row`, `bucket`, `bytes` | the row, its duration bucket and its bytes |
| `duration` | the clip's duration in the manifest, in seconds |
| `seconds` | the seconds delivered, after cutting to `max_seconds` or the window |
| `pool_hit` | whether the host decoded pool served the clip |

| steps | meaning |
|---|---|
| `bucket`, `samples`, `reads`, `bytes`, `gets`, `fetched` | as for images |
| `batch_seconds` | the duration of the longest clip in the batch, in seconds |
| `audio_seconds`, `padded_seconds` | seconds of audio and padding in the batch |
| `pool_hits` | the uses served by the host decoded pool (`forebay.tuning.Pools(decoded_pool_mb=)`) |
| `decoded_seconds` | seconds decoded across whole files for clips missing from the pool |

### Tensor (`forebay.options.ViewKind.TENSOR`)

| samples | meaning |
|---|---|
| `row`, `bytes` | the row and its bytes |
| `label` | the dataset's `label` column, or -1 without one |
| `ok` | whether every tensor has the configured size |

| steps | meaning |
|---|---|
| `samples`, `reads`, `bytes`, `fetched` | as for images |
| `gets` | one GET request per `part_size` segment of each tensor, because tensors are streamed one at a time |

### Tokens (`forebay.options.ViewKind.TOKENS`)

| samples | meaning |
|---|---|
| `source`, `source_epoch` | the window's source, and its pass over that source |
| `window` | the window's index in its source's stream (all epochs) |
| `token`, `row` | its first token in the source's stream, and the row (shard) that holds it |
| `chunk`, `bytes` | the chunk it is read with, and its bytes |

| steps | meaning |
|---|---|
| `samples` | the number of samples in the batch |
| `reads`, `gets` | the chunks first read for the step, one GET each |
| `bytes`, `fetched` | the bytes of those chunks |

### Video (`forebay.options.ViewKind.VIDEO`)

| samples | meaning |
|---|---|
| `unit`, `row`, `copy`, `bucket` | the unit, the video's row, the use of the row, and the size bucket |
| `lo`, `hi` | the unit's span, in seconds |
| `draw` | the clip's draw, in `[0, 1)` |
| `duration`, `width`, `height` | the video's duration in seconds and its dimensions in pixels |
| `ok`, `t0`, `span` | with `resolve=True`: whether the clip can be planned, its start and its span, in seconds |
| `frames`, `decoded` | frames shown and frames decoded. `decoded_exact` marks counts measured from a clip. |
| `decoded_upper` | upper bound counting all packets in the clip’s groups of pictures |
| `gets`, `bytes`, `aligned`, `short` | with `resolve=True`: GET requests, bytes, whether the clip starts on a keyframe, and whether the video is shorter than the clip |

| steps | meaning |
|---|---|
| `bucket`, `samples` | the step's bucket and samples |
| `decoded`, `decoded_px`, `gets`, `bytes`, `fetched` | decoded frames and pixels, GET requests and bytes. These counts are zero unless `resolve=True`. |
