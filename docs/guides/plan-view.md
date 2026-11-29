# Querying the plan

Ask forebay what a pipeline will read, and how fast it can go, before or during training. The plan
view needs no GPU and does no IO for images, audio and tensors; it uses the same plan, index and
selection code as the lanes, and `bench/plan/check_plan_view.py` checks it against delivered batches.
What it plans per lane:

- **image**: rows and labels of every step (no IO);
- **audio**: rows, buckets and clip lengths, padding per batch (no IO);
- **video**: videos, units, buckets and clip draws (no IO). With `resolve=True`, each clip's start,
  span, frames decoded, GETs and bytes, from the videos' media indexes (small reads the lane does
  anyway). Clip starts match the delivered `start` exactly.

[`Pipeline.plan_view`][forebay.Pipeline.plan_view] returns a [`PlanView`][forebay.plan_view.PlanView].
Query it with SQL (SQLite, standard library), or as numpy / pandas columns:

```python
--8<-- "snippets/planview_query.py"
```

```text
PlanView(image: data/ds, shuffle=forebay.Shuffle.GLOBAL, 16 steps x 32: 1.00 GETs / sample, 0.01 MB / GET)
[{'label': 0, 'n': 128}, {'label': 1, 'n': 128}, {'label': 2, 'n': 128}, {'label': 3, 'n': 128}]
{'steps': 16, 'samples': 512, 'epochs': [0, 1], 'epoch_fraction': 2.0, 'distinct_units': 256, 'labels': 4, 'label_entropy_bits': 2.0, 'labels_per_batch_mean': 4.0, 'gets_per_step': 32.0, 'gets_per_sample': 1.0, 'mb_per_get': 0.006, 'over_read': 0.0}
io 533 {'io': '533', 'decode': '25000', 'train': 'inf', 'h2d': 'inf'}
1.0
```

Here 16 steps of 32 span two epochs of the 256 toy images. The files are indexed in place, so each
sample is its own GET whatever the shuffle (`Runs(8)` also gives 1.0); a [bake](../concepts/bake.md)
is what makes the plan's order matter for requests. `estimate()` models the toy set as object storage
at 60 ms, so IO binds; `train` and `h2d` are `inf` because no training step or transfer rate was
given.

## Tables and columns

```python
view = pipe.plan_view(steps=500)
view.sql("SELECT label, COUNT(*) AS n FROM samples GROUP BY label ORDER BY n DESC LIMIT 10")
view.sql("SELECT step, gets, fetched / 1e6 AS mb FROM steps ORDER BY gets DESC LIMIT 5")
view.save("plan.sqlite", estimate=view.estimate())   # tables samples, steps, meta, estimate
#   sqlite3 plan.sqlite "SELECT json_extract(value, '$.binding') FROM meta WHERE key = 'estimate'"
```

`meta` holds key / JSON value pairs: kind, source, batch, shuffle, resolved, epoch_samples, ceiling,
summary and (with an estimate) its model and per-stage rates.

```python
pipe = (forebay.Pipeline(forebay.Plan(forebay.Dataset("s3://bucket/imagenet"), batch=128, shuffle=forebay.Shuffle.GLOBAL))
        .image(size=224).to_torch("cuda:0").map(normalise))

view = pipe.plan_view(steps=500)          # PlanView: numpy columns
view.samples                              # per image / clip: step, slot, position, epoch, unit, row, rows, label, bytes
view.steps                                # per step: step, merge_group, samples, reads, bytes, gets, fetched
view.summary()                            # labels per batch, label entropy, bytes quantiles, GETs/sample, MB/GET
samples, steps = view.to_pandas()         # for plotting

pipe.plan_view(shuffle=forebay.Runs(64)).summary()   # compare another plan without changing the pipeline
```

The columns of every lane are listed in the [`PlanView`][forebay.plan_view.PlanView] reference.
`plan_view(shuffle=...)` compares other plans for every pipeline (checked against pipelines built with
that shuffle).

GETs: a merged read can serve several steps of a merge group (block shuffles merge across batches).
Each step carries its share, split by the bytes the read serves it, so the per-step `gets` values are
fractional and sum to the real request count.

Audio steps carry `batch_seconds` (T of the `[B, C, T]` batch), `audio_seconds` and `padded_seconds`;
video steps carry frames decoded and decoded pixels, which `estimate()` turns into NVDEC time with this
machine's calibration (`python -m forebay.tools.calibrate`) or the RTX 2060 SUPER defaults.

## The ceiling and the estimate

```python
pipe.ceiling(train_step)                  # IO-free limit: one cached batch, .map + your step, repeated
view = pipe.plan_view()                   # now carries the ceiling: view.ceiling["step_ms"], ["samples_per_s"]
view.estimate()                           # per-step io_ms / decode_ms / bound_ms, samples_per_s, binding stage
view.estimate(latency_ms=60, concurrency=32, decode_ms_per_sample=0.4, decode_threads=10)

for _ in pipe: ...                        # train a while, then
pipe.explain()                            # loader rate vs ceiling; gains capped at the ceiling
```

[`Pipeline.ceiling`][forebay.Pipeline.ceiling] and [`Pipeline.explain`][forebay.Pipeline.explain] are in
[Explain and check](../concepts/explain.md#the-ceiling), which shows a run and its output
(`step_ms`, `samples_per_s`, `batch`, `with_step`, `maps`).

`estimate()` is a pipelined model: each step costs the slowest of

- IO: its GETs over `concurrency` streams paying `latency_ms`, plus its fetched bytes at `bandwidth_gbps`;
- decode: its samples x `decode_ms_per_sample` / `decode_threads` (optional);
- training: `step_ms`, by default the measured `ceiling()`.

Defaults: object storage 25 ms, 1 GB/s, 64 streams; local files 0.1 ms, 3 GB/s, 16 streams.
`stage_samples_per_s` gives each stage's own rate, so a plot can show where speeding a stage stops
paying.

Checked on an RTX 2060 SUPER with ImageNet val from S3 (rustfs + 20 ms), ResNet-18 at 128 px, batch 128:

| plan | ceiling | estimate | measured |
|---|---|---|---|
| global shuffle | 4,134 | 2,223 (IO-bound) | 2,335 |
| runs:64 | 4,124 | 4,124 (training-bound) | 3,951 |

## Decode costs

- video: frames decoded x NVDEC time per frame. The lane skips non-reference pictures it does not
  show, which only the media bytes tell, so `resolve=True` reads the media of `media_sample` clips
  (default 32) for exact counts (`decoded_exact`) and scales the rest. The time per frame comes from
  `python -m forebay.tools.calibrate --video <your files>`, which measures NVDEC on your videos;
  without it, a synthetic 720p reference.
  K400 320p, RTX 2060 SUPER: 101 clips/s predicted vs 111 measured with `--video` (random starts),
  112 vs 125 keyframe-aligned; 84 vs 111 with only the synthetic reference.
- audio: `decode_ms_per_audio_second` (`explain()` reports the measured value).
- images: `decode_ms_per_sample` (`explain()` reports the measured value).
