# Explain and check

A loader can deliver twice as many images per second without making training
any faster. If the model already has its next batch when it needs it, speeding
up the loader won’t shorten a step.

Start by measuring how long your training loop waits for data. If you’re
still setting up the pipeline, [Before you train](../guides/before-training.md)
shows what you can check before the first step.

| Question | Call | When | Reads data |
|---|---|---|---|
| Is my loop waiting on the loader, and what should I change? | [`Pipeline.explain`][forebay.Pipeline.explain] | during or after a run | no, it reads the run's counters |
| How fast could training go if the loader were free? | [`Pipeline.ceiling`][forebay.Pipeline.ceiling] | any time | one batch (`batches=`), read once |
| Can the data meet my spec? | [`Pipeline.check`][forebay.Pipeline.check] | before a run | no |
| What would other plans cost? | [`Pipeline.tradeoffs`][forebay.Pipeline.tradeoffs] | before a run | no |
| How much memory will it hold? | [`Pipeline.resources`][forebay.Pipeline.resources] | before a run | no |
| What will a given sample, or step, look like? | [`Pipeline.item_at`][forebay.Pipeline.item_at], [`Pipeline.batch_at`][forebay.Pipeline.batch_at] | any time | that batch |

The answers tell you whether to [prime](priming.md), to [tune](tuning.md) or to change the
[shuffle](shuffle.md).

## explain

`explain()` tells you whether the training loop waited on the loader and, if so, what to change. Iterate
the pipeline for at least a few hundred samples, then call it. Start-up is excluded from the
rates. It returns a [`Report`][forebay.explain.Report], which `print` shows.

```python
--8<-- "snippets/explain_report.py"
```

```text
--8<-- "snippets/output/explain_report.txt"
```

In this report the loop waited for data 83% of the time. The 12 decode
threads were 99% busy, so the first suggestion is to reduce the work of
decoding images. The loop only computes a mean. Run the same check with
your model to see how much of that wait remains during training.

A CUDA step returns before the GPU has finished it, so a loop can wait for a batch while the
GPU is still busy with earlier steps. The loader is then not what holds up training. For a PyTorch
pipeline on one GPU, Forebay checks for this while the loop runs. If it explains the waiting, or if
fewer than ten batches came after the first, the verdict is `undetermined` and `loader_bound` is
`None`. [`pipe.ceiling(train_step)`](#the-ceiling) then settles it.

The wait percentage covers the time from the first batch to the latest.
The report lists the time to the first batch separately.

| `Report` field | Content |
|---|---|
| `summary` | lines of text: the delivered rate, decode work and thread utilisation, where the wait went, the tuning in effect, and the time to the first batch |
| `findings` | a list of [`Finding`][forebay.explain.Finding]s, in order of estimated gain (below) |
| `loader_bound` | `True` when the loop waited on the loader more than a tenth of the time, `False` when it did not, `None` when the run does not tell (below); the summary's verdict line says the same |
| `hw_jpeg` | batched nvJPEG facts, for image pipelines that use it |
| `as_dict()` | the same as JSON-ready data, with enums as their wire names, for logging |

| `Finding` field | Content |
|---|---|
| `title` | the change, in one line |
| `why` | the measurement behind it |
| `do` | the call or argument that applies it |
| `gain` | an estimate used to order the findings, where 1.0 means no gain; capped at the ceiling once one is measured |
| `kind` | `speed`, `cost` (CPU, bytes or setup time), or `quality` (what the pipeline delivers rather than how fast) |

If the loader is not the bottleneck, the report says so ("Nothing to change"). If it is, but no check found
the cause, the report says that and points to `ceiling`.

What `explain` looks at depends on the source. Some findings it can give:

- **Images:** decode is CPU-bound; use more decode threads; store the frames as FBZC and decompress them on
  the GPU; items spilled past the pinned staging; unreadable items were skipped or decode failures replaced.
- **Audio:** bucket clips by duration, with the padding share before and after; issue fewer, larger reads;
  decode is CPU-bound.
- **Video:** use more NVDEC sessions; re-encode with short GOPs; store a downscaled copy or pre-crop the
  videos when the sources are much larger than the output; turn on the decoded pool.
- **Tensors and object storage:** the PCIe link binds; latency or store throughput binds; tensors are too
  small per GET; read more items at once.
- **Every source:** map stages that run on the loop's thread take a share of the wait; measure the IO knobs with `forebay.tune`.

`explain()` raises `RuntimeError` if the pipeline has not been iterated yet, and `NotImplementedError` for
a pipeline that has none of the sources it covers.

[`Pipeline.stats`][forebay.Pipeline.stats] gives the raw counters behind `explain`. It reports the steps and
samples delivered, `samples_per_s`, the time the consumer waited for a batch (`wait_ms_mean` over the whole
run, and `wait_ms_p50`, `wait_ms_p95` and `wait_ms_p99` after the first batch), the time from one batch to the
next (`step_ms_p50`, `step_ms_p95`), and the IO scheduler's summary for each source under `io`. A
batch that failed on its way to the loop (a `.map` that raised, a failure limit exceeded) is not counted. Its rate counts from the start of
iteration, start-up included: 649/s above, against 18,144/s steady-state in `explain`. So compare a
benchmark with `explain`'s rate, not with `stats()`. Use `stats()` for a logging hook and `explain()` for a
diagnosis.

## The ceiling

Speeding up the loader helps only until the training step becomes the limit. `pipe.ceiling(step)` measures
that limit. It reads `batches` real batches once, then runs your `step(batch)` on them over and over, with
the pipeline's `.map` transforms applied each time, so nothing is read or decoded. The pipeline's position
is unchanged.

```python
--8<-- "snippets/explain_ceiling.py"
```

```text
{'step_ms': 0.3268145000038203, 'samples_per_s': 195829.74439399684, 'batch': 64, 'with_step': True, 'maps': 0}
0.33 ms per step = 195830 samples/s at most
['ceiling: 195830 samples/s IO-free (your training step, 0.3 ms per batch of 64); the loader delivers 55361/s = 28% of it; at most 3.5x more from any loader change']
0.33 ms per step in the view; estimate() trains at that step time by default
```

Once the ceiling is measured, `explain()` says how close the loader is to it and caps every finding's
`gain` there. When the loader is within 10% of the ceiling, it reports that "the loader is not what limits
training", and the verdict is `training-bound`. [`pipe.view()`][forebay.Pipeline.view] carries the ceiling into its `estimate()`. With `step=None`, `ceiling` measures
the delivery rate of cached batches.

Call it with the real training step, because a cheaper stand-in measures a ceiling you will not reach.
[Querying the plan](../guides/plan-view.md) describes the model that combines it with IO and decode.

## check

`pipe.check()` finds problems in the spec and the plan before reading a byte, so a spec the data cannot
meet fails in seconds rather than hours into a run. It returns a
[`CheckReport`][forebay.check.CheckReport], a list of [`Issue`][forebay.check.Issue]s ordered worst first.
Each issue has a severity, a title, a detail with the measured number, and a fix. `.errors` holds the errors
alone, and `print` shows the report. Nothing here prints by itself: every report is returned.

`check()` raises [`forebay.errors.CheckFailed`][forebay.errors.CheckFailed], which carries the report, when it
finds an error. `raise_on=forebay.options.Severity.WARNING` fails on warnings too, and `raise_on=None` only returns the
report. A rule counts as unmet when fewer than its `min_share` of planned batches (0.95 by default) meet it;
lower it, as in `forebay.Distinct(min_share=0.8)`, to accept a plan that sometimes breaks the rule. The spec
checks also run when iteration starts, as Python warnings, and do not stop it.

```python
--8<-- "snippets/explain_check_tradeoffs.py"
```

```text
[error] Distinct rule met in 0.0% of batches: over 300 planned steps, below min_share=0.95 (policy forebay.RulePolicy.CARRY)
    fix: smaller StorageWindow(block_mb) or larger pool_mb mixes more groups per window; or a coarser attribute; or Distinct(..., min_share=...) to accept the plan
['error'] 1
plan                                                        samples/s   bound  GET/smp  MB/smp read/use  $/epoch divers. div.min missing rule ok   pool
  shuffle=forebay.Shuffle.GLOBAL, no window                     61345      io    0.031   0.012     7.73   0.0000    1.00    1.00       0       -      -
  shuffle=forebay.Runs(32), no window                           78512      io    0.031   0.002     1.00   0.0000    1.00    1.00       0       -      -
* window(reuse=1, pool=256MB, block=2MB)                       485717      io    0.004   0.002     1.01   0.0000    1.00    1.00       0       -      -
* window(reuse=4, pool=256MB, block=2MB)                       485717      io    0.004   0.002     1.01   0.0000    1.00    1.00       0       -      -
* window(reuse=1, pool=256MB, block=8MB)                       485717      io    0.004   0.002     1.01   0.0000    1.00    1.00       0       -      -
* window(reuse=4, pool=256MB, block=8MB)                       485717      io    0.004   0.002     1.01   0.0000    1.00    1.00       0       -      -
* window(reuse=1, pool=256MB, block=32MB)                      485717      io    0.004   0.002     1.01   0.0000    1.00    1.00       0       -      -
* window(reuse=4, pool=256MB, block=32MB)                      485717      io    0.004   0.002     1.01   0.0000    1.00    1.00       0       -      -
* = Pareto (no other plan is faster, uses fewer GETs and mixes as well at once)
```

The spec asks for 64 distinct labels per batch from a dataset that has 4, which no plan can deliver. The
plan check finds this by planning 300 steps (`steps=`), without IO. `check(plan=False)` runs only the
instant spec checks. The checks cover:

- fields and texts that cannot be delivered, and labels outside `Mixup(num_classes=)` (a column that the dataset
  does not have raises when the pipeline is built);
- buffers that do not fit in the memory that is free: an error when the pipeline could not start, a warning
  when it could run short later;
- rules the data cannot meet: `Distinct` with more uses than steps, `Homogeneous` groups smaller than a
  batch, and `PerBatch` groups below `k` or a `k` that does not divide the batch;
- a `where=` filter that keeps almost nothing, oversampling without a window (each use is another read),
  weights above the window's reuse budget, and weights that concentrate the epoch;
- windows that defeat themselves: too few blocks, a GPU decoded pool smaller than a window or without
  reuse, and boxes that re-read their volume;
- with `plan=True`: the share of batches that meet the rule as planned, more than 0.5 GETs per sample on
  remote sources, reads that fetch more than the samples use, and padded boxes;
- with `plan=True`, for documents packed with a loss mask: the documents cut to a sample and those that lose every
  supervised target to the cut (see [Language models](../guides/language-models.md#documents-cut-by-packing)).
  This check reads the document index and the cut documents' loss masks.

## tradeoffs

`pipe.tradeoffs()` shows what each candidate plan would cost in speed, requests and mixing, so you can pick
one before paying for any IO. By default the candidates are the
classic shuffles and a grid of window reuse and block sizes; you can pass your own as
`candidates=[{...Plan overrides...}]`. Each candidate is planned without IO and costed with the same
pipelined model as `PlanView.estimate` ([Querying the plan](../guides/plan-view.md)). Extra keyword
arguments, such as `latency_ms=`, `concurrency=`, `decode_ms_per_sample=` and `step_ms=`, go to that model.
The table above is the primed toy set, modelled as object storage at 25 ms per GET:

| Column | Meaning |
|---|---|
| `samples/s`, `bound` | the estimated rate and the binding stage (io, decode, h2d or train) |
| `GET/smp`, `MB/smp`, `$/epoch` | requests and bytes per sample, and the GET cost of an epoch at S3 prices |
| `read/use` | fetched bytes over the bytes the samples use: below 1 means reuse, above 1 means over-read |
| `divers.`, `div.min` | distinct labels per batch against i.i.d. sampling from the plan's label distribution (after `where`, `rows` and the weights), where 1 is as random as i.i.d.: the median and the lowest over windows spread through the first two epochs and the ranks |
| `spread` | how much the counts of each label vary between batches, as a multiple of i.i.d. sampling's, in the worst window: 1 is a true shuffle |
| `missing` | the most labels the plan uses that one window held none of |
| `rule ok` | the share of batches that meet the plan's rule |
| `pool` | the share of decode work that a decoded pool serves |
| `*` | on the Pareto set: no other plan is faster, uses fewer GETs and mixes as well at once |

Every number is a pure function of the spec, so the curve can be recomputed at any time. Here a shuffled
epoch of the primed set costs 0.031 GETs per sample with 7.7x over-read, while any window plan costs 0.004
with none. The model puts them at 61k and 486k samples per second.

That is a model of IO over 8 planned steps of a toy set, not a measurement. Measured on ImageNet over a local
S3 store with 20 ms of added latency, a window plan delivered 8,188/s and a global shuffle 1,970/s; the model
ranked the plans in that order and put their rates 1.1 to 2 times too high
([Choosing settings](performance.md#object-store-s3)). Diversity is the price of the cheaper plans, and the table
is how you see it.

## trace and debug

When `explain` is not enough, look at a timeline. [`forebay.trace(trace_path)`][forebay.trace] records what
the sources do inside the block as Chrome trace JSON, which you can open in ui.perfetto.dev. It shows per-item decode spans on the decode threads and the sources'
waits and uploads. On the consumer's thread it shows `python.wait`, time blocked on the loader, against
`python.step`, your training step between batches. Every span is named `<part>.<stage>`:

| Spans | What they time |
|---|---|
| `image.*`, `video.*`, `tensor.*`, `audio.*`, `boxes.*`, `decode.*`, `rows.*`, `pool.*` | the sources' decode, reads, waits and uploads |
| `augment.run`, `geometric.run`, `kernel.run`, `exec.*` | the built-in transforms and their copies |
| `plan.group`, `plan.window.*`, `plan.media.*`, `media.group`, `video.clip_groups` | planning each step's samples |
| `feed.tap.wait`, `feed.tap.plan` | sources that share one plan: waiting for it, and planning a step for all of them |
| `join.wait`, `join.settle`, `join.resolve`, `join.lock`, `join.export` | a pipeline of several sources: waiting for each source's part (`branch` names it by index), settling failed samples, and handing the parts to Python |
| `python.batch`, `python.per_step`, `python.join.merge`, `python.lists.gather`, `python.media.step`, `python.export`, `map.<Stage>` | Python's work on each batch: wrapping a source's arrays for the array library, plan bookkeeping, merging several sources' parts, gathering list fields, `to_numpy`'s host copies, `.map` stages |

Under Nsight Systems the engine's spans appear as NVTX ranges in the `forebay` domain, with no `trace` needed.

### With the PyTorch profiler

`torch.profiler` shows Forebay's GPU kernels and uploads beside the model's. While it records, the loop's wait for a
batch (`forebay.wait`) and your `.map` stages (`forebay.map.<Stage>`) are ranges too, so they are in its trace and in
`key_averages()`. This needs no setting.

[`forebay.add_to_torch_trace`][forebay.add_to_torch_trace] adds the engine's spans to the exported file, on the same clock:
reads, decoding and uploads, with one row per engine thread. Call it after the export, inside a `forebay.trace()` block:

```python
--8<-- "snippets/torch_profiler.py"
```

With a schedule, each exported file gets the spans of its own steps.

```python
--8<-- "snippets/explain_trace.py"
```

```text
1361 events; image.decode.jpeg, image.item, image.upload, image.wait, plan.group, python.batch, python.export, python.per_step
```

`max_events` caps the number of spans at 2,000,000 by default. Spans over the cap are dropped with a
warning.

The [log](../guides/logging.md) says what the engine did, and why a sample failed.

[`forebay.debug`][forebay.debug] sets process-wide switches:

- `verify=True` checks every video clip's frames against a separate decode. It is slow and meant for tests.
- `no_skip=True` feeds every packet to the decoder, so no non-reference pictures are skipped.

## Limits

- `explain()` reads the sources' own counters and does not profile your training step. Use `trace` or Nsight
  for that.
- Estimates (`gain`, `tradeoffs`, `pipe.view().estimate()`) are models with stated assumptions. The video
  estimates use a calibration of NVDEC on this machine (`forebay calibrate`), or defaults
  fitted on an RTX 2060 SUPER, and `explain()` says which it used. Treat the order of the findings as
  reliable and their magnitudes as rough.
- `explain()` covers the image, audio, video, box, tensor and Python sources. It needs a few hundred
  samples to say anything useful.
