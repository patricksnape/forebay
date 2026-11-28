# Explain and check

forebay measures itself. Before a run, [`Pipeline.check`][forebay.Pipeline.check] finds specs the data
cannot meet and [`Pipeline.tradeoffs`][forebay.Pipeline.tradeoffs] costs candidate plans, both without
reading a byte. After (or during) a run, [`Pipeline.explain`][forebay.Pipeline.explain] says whether the
training loop waited on the loader, what the loader spent its time on, and what to change, most valuable
first, each with the measurement behind it. [`Pipeline.ceiling`][forebay.Pipeline.ceiling] gives the
speed no loader change can pass. These are the calls that tell you whether to
[bake](bake.md), [tune](tuning.md) or change the [shuffle](shuffle.md).

## explain

Iterate the pipeline for a while (a few hundred samples at least; start-up is excluded from the rates),
then ask. `explain()` prints the report and returns a [`Report`][forebay.explain.Report].

```python
--8<-- "snippets/explain_report.py"
```

```text
check: no problems found
{'steps': 31, 'samples': 1984, 'samples_per_s': 1382.07, 'wait_ms_mean': 15.69, 'wait_ms_p99': 448.23}
forebay explain
===============
delivered: 1920 images in 0.1 s = 32813.8/s; the training loop waited 65% of the time for batches
decode: 2112 images (0 PNG, 0 FBZC, 2112 JPEG), 0.01 MB each; 12 decode threads 62% busy
verdict: loader-bound
map stages on the consumer's thread: Augment 0.36 ms per batch (of a 1.3 ms wait per batch)
ceiling: not measured; pipe.ceiling(train_step) measures the IO-free limit (one cached batch repeated), so speedups can be capped where they stop paying
tuning: Tuning(defaults) (lane defaults)
first batch after 1.4 s (planning, lane start-up; excluded above)

1. Measure this machine's IO knobs (fb.tune)
   why: the loop waits for data and the IO knobs are at their defaults; their best values depend on the machine (cores, L3, DRAM / PCIe bandwidth, store latency): on the dev box the tensor lane went from 84% to 98% of PCIe by staging less
   do:  rep = fb.tune(pipe); rep.tuning.save(PATH); then .to_torch(..., tuning=fb.Tuning.load(PATH))

True 1
['findings', 'hw_jpeg', 'loader_bound', 'summary']
```

The loop here does nothing but a mean, so it waits for the loader 65% of the time: `loader_bound` is
`True`. In a real run the number to read is that wait, not the loader's own rate.

| `Report` field | Content |
|---|---|
| `summary` | lines of text: delivered rate, decode work and thread utilisation, where the wait went, the tuning in effect, time to the first batch |
| `findings` | list of [`Finding`][forebay.explain.Finding], most valuable first (below) |
| `loader_bound` | `True` when the loop waited on the loader, `False` when not, `None` when not determined |
| `hw_jpeg` | batched nvJPEG facts for image pipelines that use it |
| `as_dict()` | the same as JSON-ready data (enums as their wire names), for logging |

A `Finding` has a `title`, the measured `why`, the `do` (the call or argument that applies it), an
estimated `gain` (1.0 = none, used to order findings; capped at the ceiling when one was measured) and a
`kind`: `speed`, `cost` (CPU, bytes or setup time) or `quality` (what the pipeline delivers rather than
how fast). If the loader is not the bottleneck it says so ("Nothing to change"); if it is but no check
found the cause, it says that and points to `ceiling`.

What it looks at depends on the lane. Examples of findings, from the source:

- images: decode is CPU-bound, use more decode threads, store the frames as FBZC and decompress on the
  GPU, items spilled past the pinned staging, unreadable items skipped or decode failures replaced;
- audio: bucket clips by duration (padding share before and after), issue fewer larger reads, decode is
  CPU-bound;
- video: more NVDEC sessions, re-encode with short GOPs, store a downscaled copy or pre-crop the videos
  when sources are much larger than the output, turn on the decoded pool, clips skipped for a codec the
  NVDEC path cannot decode;
- tensors and object storage: the PCIe link binds, latency or store throughput binds, tensors are too
  small per GET, read more items at once;
- every lane: map stages take a share of the wait; measure the IO knobs (`fb.tune`).

`explain()` raises `RuntimeError` before the pipeline has been iterated and `NotImplementedError` for a
pipeline with none of the lanes it covers.

[`Pipeline.stats`][forebay.Pipeline.stats] is the raw side of the same counters: steps and samples
delivered, `samples_per_s`, the time the consumer waited for a batch (`wait_ms_mean`, `wait_ms_p99`) and
the IO scheduler's summary per lane under `io`. Its rate counts from the start of iteration, start-up
included (1,382/s above against 32,814/s steady-state in `explain`), so compare it with `explain`'s rate,
not with a benchmark. Use `stats()` for a logging hook, `explain()` for a diagnosis.

## The ceiling

Speeding the loader up helps only until the training step becomes the limit. `pipe.ceiling(step)`
measures that: it reads `batches` real batches once, then runs your `step(batch)` on them over and over,
with the pipeline's `.map` transforms applied each time, so nothing is read or decoded. The pipeline's
position is unchanged.

```python
--8<-- "snippets/explain_ceiling.py"
```

```text
{'step_ms': 0.309954039985314, 'samples_per_s': 206482.22556812744, 'batch': 64, 'with_step': True, 'maps': 0}
0.31 ms per step = 206482 samples/s at most
['ceiling: 206482 samples/s IO-free (your training step, 0.3 ms per batch of 64); the loader delivers 29176/s = 14% of it; at most 7.1x more from any loader change']
0.31 ms per step in the plan view; estimate() trains at that step time by default
```

Once measured, `explain()` prints how close the loader is and caps every finding's `gain` at the
ceiling (when the loader is within 10% of it, "the loader is not what limits training"); `plan_view()`
carries it into its `estimate()`. With `step=None` it measures the delivery rate of cached batches. Call
it with the real training step; a cheaper stand-in measures a ceiling you will not reach. See
[Querying the plan](../guides/plan-view.md) for the model that combines it with IO and decode.

## check

`pipe.check()` finds problems in the spec and the plan before reading a byte, and returns a
[`CheckReport`][forebay.check.CheckReport], a list of [`Issue`][forebay.check.Issue] (severity, title,
detail with the measured number, fix) worst first. `.errors` is the errors alone; `.text()` the printed
form. The same spec checks run as Python warnings when iteration starts; only `check()` raises errors.

```python
--8<-- "snippets/explain_check_tradeoffs.py"
```

```text
[warning] Distinct rule met in 0.0% of batches: over 300 planned steps (policy fb.RulePolicy.CARRY)
    fix: smaller Window(block_mb) or larger pool_mb mixes more groups per window; or a coarser attribute
['warning'] 0
plan                                                        samples/s   bound  GET/smp  MB/smp read/use  $/epoch divers. rule ok   pool
  shuffle=fb.Shuffle.GLOBAL, no window                          51758      io    0.039   0.012     7.42   0.0000    1.00       -      -
  shuffle=fb.Runs(32), no window                                78339      io    0.031   0.002     1.02   0.0000    1.00       -      -
* window(reuse=1, pool=256MB, block=2MB)                       479771      io    0.004   0.002     1.02   0.0000    1.00       -      -
* window(reuse=4, pool=256MB, block=2MB)                       479771      io    0.004   0.002     1.02   0.0000    1.00       -      -
* window(reuse=1, pool=256MB, block=8MB)                       479771      io    0.004   0.002     1.02   0.0000    1.00       -      -
* window(reuse=4, pool=256MB, block=8MB)                       479771      io    0.004   0.002     1.02   0.0000    1.00       -      -
* window(reuse=1, pool=256MB, block=32MB)                      479771      io    0.004   0.002     1.02   0.0000    1.00       -      -
* window(reuse=4, pool=256MB, block=32MB)                      479771      io    0.004   0.002     1.02   0.0000    1.00       -      -
* = Pareto (no other plan is faster, uses fewer GETs and mixes as well at once)
```

The spec asks for 64 distinct labels per batch from a dataset of 4, which the plan cannot do; the plan
check finds it by planning 300 steps (`steps=`), without IO. `check(plan=False)` runs the instant spec
checks alone. They cover:

- batch not divisible by the data-parallel ranks;
- rules the data cannot meet: `Distinct` with more uses than steps, `Homogeneous` groups smaller than a
  batch, `PerBatch` groups below `k` or `k` not dividing the batch;
- `where=` keeping almost nothing; oversampling without a window (each use is another read); weights
  above the window's reuse budget; weights that concentrate the epoch;
- windows that defeat themselves: few blocks, a GPU decoded pool smaller than a window or without
  reuse, patches that re-read their volume;
- with `plan=True`: the share of batches that meet the rule as planned, many GETs per sample on remote
  sources (above 0.5), reads that fetch more than the samples use, padded patches.

## tradeoffs

`pipe.tradeoffs()` is the cost and quality curve of candidate plans. Each candidate (by default the classic shuffles
and a grid of window reuse and block sizes, or `candidates=[{...Plan overrides...}]`) is planned without
IO and costed with the same pipelined model as `PlanView.estimate` ([Querying the plan](../guides/plan-view.md)).
Extra keyword arguments (`latency_ms=`, `concurrency=`, `decode_ms_per_sample=`, `step_ms=`) go to that
model. The table above is the baked toy set modelled as object storage at 25 ms per GET:

| Column | Meaning |
|---|---|
| `samples/s`, `bound` | estimated rate and the binding stage (io / decode / h2d / train) |
| `GET/smp`, `MB/smp`, `$/epoch` | requests and bytes per sample; GET cost of an epoch at S3 prices |
| `read/use` | fetched bytes over the bytes the samples use (below 1: reuse; above 1: over-read) |
| `divers.` | distinct labels per batch against i.i.d. sampling (1 = as random as i.i.d.) |
| `rule ok` | share of batches meeting the plan's rule |
| `pool` | share of decode work a decoded pool serves |
| `*` | on the Pareto set: nothing else is faster, uses fewer GETs and mixes as well at once |

Every number is a pure function of the spec, so the curve can be recomputed any time. Here a shuffled
epoch of the baked set costs 0.039 GETs per sample with 7.4x over-read; any window plan costs 0.004
with none, and the model says 480k against 52k samples per second. That is a model of IO over 8
planned steps of a toy set, not a measurement: the zoo's S3 runs (`shuffle=fb.Runs(64)` 7,828/s against
2,387/s global, on local rustfs with 20 ms added latency) are the real numbers
([Performance](../performance/index.md)). `diversity` is the price of the cheaper plans; the table
is how you see it.

## trace and debug

[`fb.trace(path)`][forebay.trace] records what the lanes do inside the block as Chrome trace JSON (open it
in ui.perfetto.dev): per-item decode spans on the decode threads, the lanes' waits and uploads, and on
the consumer's thread `python.wait` (blocked on the loader) against `python.step` (your training step
between batches). Under Nsight Systems the same spans are NVTX ranges in the `forebay` domain with no
`trace` needed.

```python
--8<-- "snippets/explain_trace.py"
```

```text
1195 events; image.decode.jpeg, image.item, image.upload, image.wait, python.step, python.wait, thread_name
```

`max_events` (2,000,000) caps the spans; spans over it are dropped with a warning.

[`fb.debug(log=, verify=, no_skip=)`][forebay.debug] sets process-wide switches: `log=True` prints why
each item was skipped or failed, `verify=True` checks every video clip's frames against a separate
decode (slow; for tests), `no_skip=True` feeds every packet to the decoder (no non-reference picture
skipping).

## Limits

- `explain()` reads the lanes' own counters; it does not profile your training step. For that, use
  `trace` or Nsight.
- Estimates (`gain`, `tradeoffs`, `plan_view().estimate()`) are models with stated assumptions; the video
  ones use a calibration of NVDEC on this machine (`python -m forebay.tools.calibrate`) or defaults
  fitted on an RTX 2060 SUPER, and `explain()` says which it used. Treat the ordering of findings as
  reliable and the magnitudes as rough.
- `explain()` covers the image, audio, video, patches, tensor and python lanes. It needs a few hundred
  samples to say anything useful.
