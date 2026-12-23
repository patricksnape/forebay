# Querying the plan

Inspect which samples a run will deliver and estimate the cost of reading them. A plan view
runs on the CPU and reads dataset metadata. For indexed data, you can inspect the following
information before decoding any samples.

- **Images and tensors** — source rows, labels and bytes per planned step.
- **Audio** — source rows, duration buckets, clip lengths and padding per batch.
- **Video** — source videos, spans, buckets and clip selections. Set `resolve=True` to consult
  the media indexes for clip start times, decode work and read requests.

[`Plan.view`][forebay.Plan.view] returns a [`PlanView`][forebay.plan_view.PlanView]. It needs no pipeline: the
plan's units say what each sample is, and every address comes from the dataset's manifest and indexes. You
can query it with SQL, or read it as NumPy or pandas columns:

```python
--8<-- "snippets/planview_query.py"
```

```text
PlanView(image: /home/user/project/data/ds, shuffle=forebay.Shuffle.GLOBAL, 16 steps x 32: 1.00 GETs / sample, 0.01 MB / GET)
[{'label': 0, 'n': 128}, {'label': 1, 'n': 128}, {'label': 2, 'n': 128}, {'label': 3, 'n': 128}]
{'steps': 16, 'samples': 512, 'epochs': [0, 1], 'epoch_fraction': 2.0, 'distinct_units': 256, 'labels': 4, 'label_entropy_bits': 2.0, 'labels_per_batch_mean': 4.0, 'labels_missing': 0, 'gets_per_step': 32.0, 'gets_per_sample': 1.0, 'mb_per_get': 0.006, 'over_read': 0.0}
io 533 {'io': '533', 'decode': '25000', 'train': 'inf', 'h2d': 'inf'}
1.0
```

Here 16 steps of 32 span two epochs of the 256 toy images. The files are indexed in place, so each sample
is its own GET whatever the shuffle, and `Runs(8)` also gives 1.0. A [prime](../concepts/priming.md) is what
makes the plan's order matter for requests. `estimate()` models the toy set as object storage at 60 ms, so
IO is the binding stage. `train` and `h2d` are `inf` because no training step or transfer rate was given.

## Tables and columns

```python
view = plan.view(steps=500)
view.sql(
    "SELECT label, COUNT(*) AS n FROM samples GROUP BY label ORDER BY n DESC LIMIT 10"
)
view.sql(
    "SELECT step, gets, fetched / 1e6 AS mb FROM steps ORDER BY gets DESC LIMIT 5"
)
# plan/samples.parquet, steps, meta, estimate
view.save("plan", estimate=view.estimate(step_ms=100))
```

Queries run on DataFusion, whose SQL is close to PostgreSQL's. The `meta` table has one row: kind,
dataset_dir, batch, shuffle, resolved and epoch_samples, then the ceiling's and the summary's fields as
`ceiling_step_ms`, `summary_gets_per_sample` and so on, as in `SELECT summary_gets_per_sample FROM meta`. With an
estimate, `meta` also holds its model and per-stage rates as `estimate_*`, and the `estimate`
table holds each step's times. The saved Parquet files open in any Parquet reader, such as DuckDB, pandas
or Polars.

```python
plan = forebay.Plan(
    forebay.Dataset("s3://bucket/imagenet"),
    global_batch_size=128,
    shuffle=forebay.Shuffle.GLOBAL,
)

view = plan.view(steps=500)  # PlanView: numpy columns
# per image / clip: step, slot, position, epoch, unit, row, rows, label, bytes
view.samples
view.steps  # per step: step, merge_group, samples, reads, bytes, gets, fetched
# labels per batch, label entropy, bytes quantiles, GETs/sample, MB/GET
view.summary()
samples, steps = view.to_pandas()  # for plotting

# compare another shuffle without building another plan
plan.view(shuffle=forebay.Runs(64)).summary()
```

Passing another
shuffle to `plan.view` compares other plans, and this is checked against plans built with that shuffle.

### The columns of each kind of sample

`samples` has one entry per planned sample and `steps` one per step. Every sample has a `step`, a `slot` (its
place in the batch), a `position` and an `epoch`. The other columns depend on what a sample is, which `view.kind` (a [`forebay.options.ViewKind`][forebay.options.ViewKind])
names.

#### Image (`forebay.options.ViewKind.IMAGE`)

| samples | meaning |
|---|---|
| `unit`, `row` | the planned unit, and the first dataset row it reads |
| `rows` | the rows read: more than one for clips of frames |
| `label`, `bytes` | the label and the bytes read |
| `copy` | in a window plan, which use of the row this is within the epoch |

| steps | meaning |
|---|---|
| `samples`, `reads`, `bytes`, `gets` | the step's samples, reads, bytes and GET requests |
| `merge_group` | the first step of the merge group whose GET requests also carry this step's reads |
| `fetched` | merged GET requests divided between the steps they serve, by bytes; in a window plan, a window's block reads count at its first step |
| `window`, `well_formed` | the window, and whether the batch satisfies the plan's rule |

#### Audio (`forebay.options.ViewKind.AUDIO`)

| samples | meaning |
|---|---|
| `row`, `bucket`, `bytes` | the row, its duration bucket and its bytes |
| `duration` | the clip's duration in the manifest, in seconds |
| `seconds` | the seconds delivered, after cutting to `max_seconds` or the window |
| `pool_hit` | whether the host decoded pool served the clip |

| steps | meaning |
|---|---|
| `bucket`, `samples`, `reads`, `bytes`, `gets`, `fetched` | as for images |
| `batch_seconds` | the length `T` of the `[B, C, T]` batch, in seconds |
| `audio_seconds`, `padded_seconds` | the seconds of audio, and of padding, in the batch |
| `pool_hits` | the uses served by the host decoded pool (`Tuning(decoded_pool_mb=)`) |
| `decoded_seconds` | the seconds of audio the step decodes: whole files for the clips the pool misses, since the decoder reads a file whole before cutting its window |

#### Tensor (`forebay.options.ViewKind.TENSOR`)

| samples | meaning |
|---|---|
| `row`, `bytes` | the row and its bytes |
| `label` | the dataset's `label` column, or -1 without one |
| `ok` | whether every tensor has the configured size |

| steps | meaning |
|---|---|
| `samples`, `reads`, `bytes`, `fetched` | as for images |
| `gets` | one GET request per `part_size` segment of each tensor, because tensors are streamed one at a time |

#### Tokens (`forebay.options.ViewKind.TOKENS`)

| samples | meaning |
|---|---|
| `source`, `source_epoch` | the window's source, and its pass over that source |
| `window` | the window's index in its source's stream (all epochs) |
| `token`, `row` | its first token in the source's stream, and the row (shard) that holds it |
| `chunk`, `bytes` | the chunk it is read with, and its bytes |

| steps | meaning |
|---|---|
| `samples` | the batch |
| `reads`, `gets` | the chunks first read for the step, one GET each |
| `bytes`, `fetched` | the bytes of those chunks |

#### Video (`forebay.options.ViewKind.VIDEO`)

| samples | meaning |
|---|---|
| `unit`, `row`, `copy`, `bucket` | the unit, the video's row, the use of the row, and the size bucket |
| `lo`, `hi` | the unit's span, in seconds |
| `draw` | the clip's draw, in `[0, 1)` |
| `duration`, `width`, `height` | the video's |
| `ok`, `t0`, `span` | with `resolve=True`: whether the clip can be planned, its start and its span, in seconds |
| `frames`, `decoded`, `decoded_upper` | with `resolve=True`: the frames shown, the frames the decoder decodes, and every packet of the clip's GOP groups as an upper bound. `decoded` is exact where `decoded_exact` is set, from the clip's media, and scaled from that sample elsewhere |
| `gets`, `bytes`, `aligned`, `short` | with `resolve=True`: GET requests, bytes, whether the clip starts on a keyframe, and whether the video is shorter than the clip |

| steps | meaning |
|---|---|
| `bucket`, `samples` | the step's bucket and samples |
| `decoded`, `decoded_px`, `gets`, `bytes`, `fetched` | decoded frames and pixels, GET requests and bytes; 0 unless `resolve=True` |

### How well a plan mixes

`summary()` reports `labels_missing`: the labels the plan uses that the viewed steps never reach. One view
measures only the steps it covers, though: a plan can mix well at its start and cluster later, or on another
rank. [`pipe.diversity()`][forebay.Pipeline.diversity] plans windows spread through the first epochs, one
across each epoch boundary, taking the ranks in turn, and compares each window's batches with the plan's
intended distribution after `where`, `rows` and the weights. A diversity of 1 means as many distinct
labels per batch as i.i.d. draws. A large batch can hold every label and still be uneven, so read it with the spread:
how much the counts of each label vary between batches, as a multiple of i.i.d. draws' (1 is a true shuffle).
`by=` measures another attribute, such as a camera or a source; by default it is the attribute the plan's
batch rule groups by, else the label.

```python
--8<-- "snippets/plan_view_diversity.py"
```

```text
forebay.Shuffle.NONE: first 2 steps miss 3 labels
  diversity min 0.25, median 0.25, most labels missing 3
forebay.Shuffle.GLOBAL: first 2 steps miss 0 labels
  diversity min 1.00, median 1.00, most labels missing 0
```

`pipe.tradeoffs()` reports the same median and lowest window for each candidate plan, with the labels missing.

A merged read can serve several steps of a merge group, because block shuffles merge reads across batches.
Each step carries its share of the GETs, split by the bytes the read serves it. The per-step `gets` values
are therefore fractional, and they sum to the real request count.

Audio steps carry `batch_seconds`, which is T of the `[B, C, T]` batch, along with `audio_seconds` and
`padded_seconds`. Video steps carry the frames decoded and the decoded pixels. `estimate()` turns these into
NVDEC time, using this machine's calibration from `python -m forebay.tools.calibrate`, or the RTX 2060 SUPER
defaults.

## The ceiling and the estimate

```python
# IO-free limit: one cached batch, .map + your step, repeated
pipe.ceiling(train_step)
view = plan.view()
# per-step io_ms / decode_ms / bound_ms, samples_per_s, binding stage
step_ms = 30.0  # the ceiling's step_ms, or your own measurement
view.estimate(step_ms=step_ms)
view.estimate(
    latency_ms=60, concurrency=32, decode_ms_per_sample=0.4, decode_threads=10, step_ms=step_ms
)

for _ in pipe:
    ...  # train a while, then
print(pipe.explain())  # loader rate vs ceiling; gains capped at the ceiling
```

[`Pipeline.ceiling`][forebay.Pipeline.ceiling] and [`Pipeline.explain`][forebay.Pipeline.explain] are
described in [Explain and check](../concepts/explain.md#the-ceiling), which shows a run and its output
(`step_ms`, `samples_per_s`, `batch`, `with_step` and `maps`).

`estimate()` is a pipelined model, in which each step costs the slowest of three stages:

- IO: the step's GETs spread over `concurrency` streams, each paying `latency_ms`, plus its fetched bytes
  at `bandwidth_gbps`;
- decode, which is optional: the step's samples times `decode_ms_per_sample`, divided by `decode_threads`;
- training: `step_ms`, which you pass: the `step_ms` that `pipe.ceiling()` measured, or your own step time.
  Without it, training is left out.

For object storage, the defaults are 25 ms latency, 1 GB/s and 64 streams. For local files, they are 0.1 ms,
3 GB/s and 16 streams. `stage_samples_per_s` gives each stage's own rate, so a plot can show where speeding
up a stage stops paying.

The model was checked on a Ryzen 5 3600 with an RTX 2060 SUPER and 32 GB, with ImageNet val from S3 (rustfs plus 20 ms), ResNet-18 at 128
px and batch 128:

| plan | ceiling | estimate | measured |
|---|---|---|---|
| global shuffle | 4,134 | 2,223 (IO-bound) | 2,335 |
| runs:64 | 4,124 | 4,124 (training-bound) | 3,951 |

## Decode costs

- **Video** costs the frames decoded times the NVDEC time per frame. The decoder skips non-reference pictures
  that it does not show, and only the media bytes reveal which those are. With `resolve=True`, the view
  therefore reads the media of `media_sample` clips (32 by default) for exact counts (`decoded_exact`) and
  scales the rest. The time per frame comes from `python -m forebay.tools.calibrate --video <your files>`,
  which measures NVDEC on your videos. Without it, the time comes from a synthetic 720p reference. On K400
  at 320p on an RTX 2060 SUPER, the prediction calibrated with `--video` is 101 clips/s against 111
  measured with random starts, and 112 against 125 with keyframe-aligned starts. With only the synthetic
  reference, it is 84 against 111.
- **Audio** costs `decode_ms_per_audio_second`, and `explain()` reports the measured value.
- **Images** cost `decode_ms_per_sample`, and `explain()` reports the measured value.
