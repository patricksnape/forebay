# Dataset, Plan, Pipeline

Which images will the model see at step 1000? In the [design guide](design.md)
you saw why Forebay can answer this question before training starts. Here you’ll
use the [256 images from Getting started](../getting-started/first-pipeline.md)
to find the answer and load the batch on the CPU.

## The plan is a function

Start with a [`Dataset`][forebay.Dataset]. It gives you access to the
[manifest](manifest.md), including the image paths and labels. You can use the
same dataset for any number of experiments.

A [`Plan`][forebay.Plan] describes one way to sample that dataset. In this
experiment each step has 64 images. Ask for one step, starting at step 1000.

```python
--8<-- "snippets/model_plan_function.py:plan"
```

```text
[42, 149, 13, 172, 156, 21]
```

These are the first six row numbers. Forebay hasn’t opened any JPEGs.
For a given plan, the step number determines the rows, much as an index
determines which element you get from an array. You get the same answer
whether you ask for step 1000 first or after reading step 999.

The order depends on the dataset, batch size, seed, [shuffle](shuffle.md) and
[sampling rules](sampling.md). In distributed training, the rank determines
which part of the batch you receive. The number of loader threads has no
effect on the order.

## Load the images

A [`Pipeline`][forebay.Pipeline] turns the row numbers into data your model
can use. Give it the plan and tell it which columns to read.

```python
--8<-- "snippets/model_plan_function.py:batch"
```

```text
(64, 3, 224, 224)
64000 42 cat
```

The assertion checks that the pipeline delivered the rows the plan selected.
The second line tells you about the first image in the batch.

| Value | Meaning |
|---|---|
| Position `64000` | There are 1,000 earlier steps of 64 images each. Positions start at zero. |
| Row `42` | This is the image’s index in the dataset. The same row can appear at many positions. |
| Class `cat` | The image came from the `cat` directory. |

Why distinguish a row from a position? The model can see row 42 again in the
next epoch, with a different crop. By default, each occurrence gets its own
[random choices](randomness.md). Asking for the same position again reproduces
the crop.

## Sources, stages and outputs

In this example, `Image()` and `Fields("label")` are **sources**. Both use
the same plan, so the image and label at any position come from the same row.
For video from two cameras, the same plan gives both sources the same clip times.
You don’t have to keep two iterators in sync.

Each source needs a distinct key in the batch dictionary. You can choose one
with `name=`. If a mask should follow the image’s crops and flips, declare
that relationship on the source with
`forebay.Image("mask", role=forebay.Role.MASK, belongs_to="image")` for a mask stored as PNG, or
`forebay.Tensor("mask", role=forebay.Role.MASK, belongs_to="image")` for one stored as an array.

A **stage** operates on the batch. Here `.transform` crops and normalises
the images and leaves the labels alone. Built-in stages process whole batches.
Use [`.map`][forebay.Pipeline.map] to write a Python function that takes a
batch dictionary and returns a new or modified batch.

The **output** determines the array type and device. Each builder method returns
a new pipeline. For example, `train = pipe.to_torch("cuda:0")` gives you a
PyTorch pipeline and leaves `pipe` available for inspecting NumPy arrays.

| Part | Options |
|---|---|
| Sources | [`Image`][forebay.Image], [`Video`][forebay.Video], [`Audio`][forebay.Audio], [`Tokens`][forebay.Tokens], [`Text`][forebay.Text], [`Tensor`][forebay.Tensor], [`Fields`][forebay.Fields], [`Bytes`][forebay.Bytes], [`Python`][forebay.Python] |
| Stages | [`.transform`][forebay.Pipeline.transform], [`.mosaic`][forebay.Pipeline.mosaic], [`.mixup`][forebay.Pipeline.mixup], [`.kernel`][forebay.Pipeline.kernel], [`.heatmaps`][forebay.Pipeline.heatmaps], [`.block_masks`][forebay.Pipeline.block_masks], [`.map`][forebay.Pipeline.map] |
| Outputs | [`.to_numpy`][forebay.Pipeline.to_numpy], [`.to_torch`][forebay.Pipeline.to_torch], [`.to_jax`][forebay.Pipeline.to_jax], [`.to_dlpack`][forebay.Pipeline.to_dlpack] |

If your samples pair data from different tables, [combine them into one dataset](../guides/ingest.md)
with a column for each part of the sample.

## What a sample is

In the image example, one row supplies one sample. What if each row contains
a two-hour video and your model takes a two-second clip? A single row can
provide many samples. The `units` argument of `Plan` tells Forebay how to
divide the data. The planner uses the manifest and media indexes to locate
the samples without decoding them.

| `Plan(units=)` | one sample is |
|---|---|
| [`forebay.Rows()`][forebay.Rows] (default) | a row, or a region of one (`Rows(within=, crop=)`) |
| [`forebay.RandomRows(column)`][forebay.RandomRows] | several random rows of a group, such as frames of a scene |
| [`forebay.Clips(...)`][forebay.Clips] | a window along a row's time axis: a clip of a video, or of frames stored as image rows |
| [`forebay.Spans(...)`][forebay.Spans] | a window of a row's audio |
| [`forebay.Patches(...)`][forebay.Patches] | a patch of a row's image, volume or array, at random or on a grid |
| [`forebay.TokenWindows(n)`][forebay.TokenWindows] | a window of the token stream, or whole documents packed into one |

The plan also decides how to group samples. Use [`Buckets`][forebay.Buckets]
for similar shapes or durations, a [`Budget`][forebay.Budget] to limit the
seconds of audio in a batch, or [`RandomSize`][forebay.RandomSize] to give each
step one of several image sizes. You can count the samples with `plan.samples(e)`
and the steps with `plan.steps(e)` before building a pipeline.

Each source must be able to read the units you chose. If it can’t, Forebay
raises an error when you build the pipeline and tells you which `units` to use.

## Inspect a single sample { #any-sample-before-training-reaches-it }

Earlier you started with a step number and found the rows. You can also start
with a row. Suppose you want to check how the pipeline crops row 5 in the last
epoch of a 90-epoch run. First find its position in epoch 89, then ask for
the sample at that position. This example uses PyTorch on an NVIDIA GPU.

```python
--8<-- "snippets/model_future_sample.py"
```

```text
position: 22911 step: 357
row: 5 image: (3, 64, 64) torch.uint8
the same pixels when asked again: True
```

With 64 images per step, position 22911 falls in step 357. You can inspect
the other images in that batch with `pipe.batch_at(357)`.

| call | returns |
|---|---|
| [`pipe.positions_of(row, epochs=)`][forebay.Pipeline.positions_of] | where a dataset row is delivered |
| [`pipe.item_at(position)`][forebay.Pipeline.item_at] | the sample at a position, as training will receive it |
| [`pipe.batch_at(step)`][forebay.Pipeline.batch_at] | the whole batch of a step |

In this example, `position // plan.global_batch_size` gives the step number.
Window plans, duration buckets and audio budgets can regroup samples. Use
the `step` entry returned by `item_at` to find the step in any of these plans.

Use the same pipeline and output device as in training. CPU and GPU decoders can
produce slightly different pixels. In custom code, use
[`forebay.random.Random`][forebay.random.Random] to reproduce the random draws.
If a sample was replaced after a read failure or belongs to another rank,
`item_at` raises a `ValueError`.

Each call to `item_at` or `batch_at` starts the pipeline for one batch.
To inspect a sequence of batches, iterate over `pipe.steps(start_step=...)`.

### When does a crop repeat? { #which-uses-look-the-same }

By default, each use of a row gets a fresh set of random choices. With
[`Plan(draws=...)`](randomness.md#which-uses-look-the-same), you can reuse
those choices within one epoch or across all epochs.

## Epochs

The 256 images in the tutorial divide evenly into four batches of 64.
Change the batch size to 100 and you’ll have 56 images left after two steps.
[`forebay.Last`][forebay.options.Last] determines what happens to them.

| `Plan(last=...)` | Last batch of epoch 0 | When to use it |
|---|---|---|
| `forebay.Last.WRAP` (default when shuffled) | 56 images from epoch 0 and the first 44 from epoch 1 | Training with full batches while keeping every sample |
| `forebay.Last.DROP` | The second batch of 100 is the last. The remaining 56 are skipped. | Training with full batches contained in one epoch |
| `forebay.Last.PARTIAL` | A smaller batch of 56 | Evaluation that covers each sample exactly once (default with `Shuffle.NONE`) |

With `WRAP`, a step belongs to the epoch of its first sample.
`batch["epoch"]` gives the epoch of each individual sample. In the output
below, look for `[56, 44]` at step 2.

```python
--8<-- "snippets/model_epochs.py"
```

```text
steps(0) = 3 ; epoch bounds: [(0, 3), (3, 6), (6, 8)]
step 0 items per epoch: [100, 0]
step 1 items per epoch: [100, 0]
step 2 items per epoch: [56, 44]
step 3 items per epoch: [0, 100]
epoch 0 (step, epochs in it): [(0, [0]), (1, [0]), (2, [0, 1])]
epoch 1 (step, epochs in it): [(3, [1]), (4, [1]), (5, [1, 2])]
forebay.Last.DROP epoch bounds: [(0, 2), (2, 4)] batch sizes of epoch 0: [100, 100]
forebay.Last.PARTIAL epoch bounds: [(0, 3), (3, 6)] batch sizes of epoch 0: [100, 100, 56]
```

Notice that epoch 2 has only two steps. The previous steps already included
some of its images. [Sampling rules](sampling.md) such as `RepeatFactor` and
window plans can also change the length of an epoch. Ask the plan for each
epoch’s bounds when you need them.

| Call | Result |
|---|---|
| [`plan.epoch_bounds(e)`][forebay.Plan.epoch_bounds] | The first step of epoch `e` and the first step of the next epoch |
| [`plan.steps(e)`][forebay.Plan.steps] | The number of steps in epoch `e`. `plan.steps()` gives the count for epoch 0. |
| [`plan.samples(e)`][forebay.Plan.samples] | The number of samples in epoch `e` across all ranks |
| [`pipe.epoch(e)`][forebay.Pipeline.epoch] | The batches for those steps, then iteration stops |
| [`pipe.steps()`][forebay.Pipeline.steps] | The same batches in a continuous stream across epochs |

With `PARTIAL`, ranks can receive unequal shares of the last batch. Some
may receive no samples at all. For accuracy, sum the correct predictions
and the sample counts across ranks, then divide the totals.

[`Buckets`][forebay.Buckets] requires `WRAP` because samples wait for their
bucket to fill. An audio [`Budget`](sampling.md#budget-batching) supports
`WRAP` and `PARTIAL`. With `PARTIAL`, leftover clips form smaller batches.

## Exact resume

Suppose you stop after step 2. The loader may already have prepared several
more batches. If you skipped those batches on restart, the model would miss
some of the training data. Forebay records the next step your loop needs,
which is step 3.

Save [`pipe.state_dict()`][forebay.Pipeline.state_dict] with the model.
Rebuild the pipeline and call [`load_state_dict`][forebay.Pipeline.load_state_dict]
before you resume the loop.

```python
--8<-- "snippets/model_resume.py"
```

```text
saved; the next step is 3
resumed at step 3
```

The same rule applies to `pipe.epoch(e)`. When you request the epoch containing
the saved step, iteration resumes at that step.

- **Keep the sample order reproducible.** Use the same dataset rows, contents
  and settings that determine which samples share a batch. Forebay records a
  fingerprint of the plan. If the fingerprint differs or has an incompatible
  format version, `load_state_dict` raises a `ValueError`.
- **Keep the transforms too.** With other transforms the same samples come in
  the same order, prepared differently. `load_state_dict` warns and lists what changed.
- **You can change the machine.** You can move the dataset, add annotations
  or change [`Tuning`][forebay.Tuning]. Most plans also let you change the number
  of GPUs. Audio batches sized by [`Budget`][forebay.Budget] depend on the
  number of data-parallel ranks, so keep that number the same.
- **Most plans can go straight to the saved step.** Duration buckets and
  audio budgets need to reconstruct earlier batches from metadata. The later
  the checkpoint, the longer this can take.

The checkpoint also records `position` within this rank’s stream. For ordinary
full batches this is `step * local_batch_size` unless unreadable samples were
skipped. Forebay uses it only when the number of ranks stays the same.

## Split a batch across GPUs { #any-number-of-gpus }

`global_batch_size` counts samples across all data-parallel processes.
Each process has a number, its *rank*, that identifies which share to read.
For a global batch of 64, eight ranks get eight images each. If you resume
with two ranks, each gets 32 images from the same global batch.

```python
--8<-- "snippets/model_resume_ranks.py"
```

```text
8 ranks: 8 samples each; stopped after step 2
rank 0 of 2: 32 samples, from step 3
rank 1 of 2: 32 samples, from step 3
```

The loop simulates separate processes. The global batch size must be divisible
by the number of ranks.

When you use a PyTorch `DeviceMesh`, processes that work on different parts of
the same model need the same samples. [`forebay.data_parallel`][forebay.data_parallel]
finds the data-parallel rank and group size. In this 2 × 2 mesh, ranks 0 and 1
share one half of the batch. Ranks 2 and 3 share the other half.

```python
--8<-- "snippets/model_data_parallel.py"
```

```text
rank 0: dp rank 0 of 2, local batch 32, first rows [243, 133, 160]
rank 1: dp rank 0 of 2, local batch 32, first rows [243, 133, 160]
rank 2: dp rank 1 of 2, local batch 32, first rows [222, 146, 253]
rank 3: dp rank 1 of 2, local batch 32, first rows [222, 146, 253]
```

One process can also drive [several GPUs](../guides/multi-gpu.md#one-process-several-gpus).
Pass a list of devices to [`.to_torch`][forebay.Pipeline.to_torch] to get one batch per device.

## What a batch contains

Each iteration yields a step number and a batch dictionary. The sources supply
the data and any fields you request. Forebay adds metadata so you can tell
where each sample came from.

To see the keys, shapes, data types and devices without advancing the loop,
call [`pipe.batch_schema()`][forebay.Pipeline.batch_schema]. This example uses
the [dataset from Sampling and balance](sampling.md) and requests its
`kind` and `quality` columns.

```python
--8<-- "snippets/model_batch.py"
```

```text
key       kind   type       dtype      shape                 device
crop      array  Tensor     float32    (8, 4)                cpu
image     array  Tensor     uint8      (8, 3, 16, 16)        cuda:0
position  array  ndarray    int64      (8,)                  cpu
row       array  ndarray    int64      (8,)                  cpu
flip      array  Tensor     bool       (8,)                  cpu
failures  count  int
epoch     array  ndarray    int64      (8,)                  cpu
draw      array  ndarray    int64      (8,)                  cpu
kind      array  Tensor     int64      (8,)                  cuda:0
quality   array  Tensor     float64    (8,)                  cuda:0
['cat', 'dog', 'fox', 'owl']
```

In this PyTorch example, `image`, `kind` and `quality` are tensors on
the GPU. The `row`, `position`, `epoch` and `draw` arrays stay on the CPU as
NumPy arrays.

[`Fields`][forebay.Fields] preserves numeric types, so a 64-bit integer ID
stays exact. The text column `kind` arrives as integer codes. The last line
of output lists the names in code order. For example, code 2 means `fox`.

Stages can change or add entries. For example, `.transform` changes `image`,
`.mixup` adds `target`, `.heatmaps` adds `heatmap` and `.block_masks` adds `image_mask`. Forebay checks for
[reserved names][forebay.keys] when you build the pipeline. Leave these
entries intact in your own `.map` functions.

The table lists common batch keys for each source.

| source | entries, besides `row`, `position`, `epoch` and `draw` |
|---|---|
| `forebay.Image` | `image`, `crop`, `failures`. Depending on the plan and the transforms: `flip`, `unit`, `bucket`, `image_size` |
| `forebay.Video` | `video`, `start`, `frame`, `crop`, `unit`, `bucket`, `short`, `failures`, `replaced`. With `audio=`: `audio`; with a [`forebay.Tensor`](../guides/video.md#features-with-the-clip) beside it: each tensor with its `<name>_len` |
| `forebay.Audio` | `audio`, `length`, `bucket`, `failures`, `replaced` |
| `forebay.Fields` | each column you name, such as `label` |
| `forebay.Tensor` | each column, `failures`. With `pad=`: `<name>_len`. Under `Patches` of volumes: `class`, `centre`, `start`, `replaced` |
| `forebay.Python` | what your function returns |

## Samples that cannot be read

If the JPEG at row 42 is damaged, should the loader skip ahead to the next
image? Doing so would shift every later batch. Instead, Forebay keeps the slot
in the batch and counts the failure in `batch["failures"]`.

By default, another sample from the batch fills the slot. During evaluation
you may prefer to stop at the first failure with `max_failures=0`, or fill
the slot with zeroes and exclude it from your metrics.

This script damages a **copy** of the example images. It reads three steps
with the default settings, repeats the run with a limit of two failures and
then tries again with zeroes in the failed slots.

```python
--8<-- "snippets/model_failures.py"
```

```text
step 0: failures 2
step 1: failures 1
step 2: failures 3
  row 160, 032.jpg: unsupported JPEG: JPEG without a frame header
step 0: failures 2
raised: forebay: 3 failed samples in 128 delivered exceeds max_failures=2
  row 160, 032.jpg: unsupported JPEG: JPEG without a frame header
step 0: failures 2, valid 62 of 64
step 1: failures 1, valid 63 of 64
step 2: failures 3, valid 61 of 64
  row 160, 032.jpg: unsupported JPEG: JPEG without a frame header
```

The first step has two failures. With `max_failures=2`, the next failure
stops the run before the loop receives step 1. In the final run, the loop
receives all three batches and can count the valid samples in each.

!!! note "The default limit is 10%"
    After the first 1,000 samples, Forebay monitors the recent failure rate
    over a window that grows to between 5,000 and 10,000 samples. By default,
    it warns at 1% and stops above 10%. Set `max_failure_rate` to change the
    limit. The warning threshold is one tenth of that limit. You can also
    set an absolute count with `max_failures`.

Pass `on_failure` to any `to_*` method to choose how to fill the failed slots.

| `on_failure` | One sample fails | Every sample in the batch fails |
|---|---|---|
| [`OnFailure.REPLACE`][forebay.OnFailure] (default) | Copy another sample from this batch | Use the nearest readable batch |
| `OnFailure.REPLACE_OR_ZERO` | Copy another sample from this batch | Fill the batch with zeroes |
| `OnFailure.ZERO` | Fill the sample with zeroes | Fill the batch with zeroes |

A replacement includes every source and field, including the label, row number
and start time. If a whole batch fails, `REPLACE` uses the nearest readable
step before or after it, including the results of its map functions. Resuming
selects the same step for the same failures.

When Forebay fills data with zeroes, it keeps the original row, label and other
fields. Both zero-fill policies add [`batch["valid"]`][forebay.keys.Meta.VALID],
a Boolean array on the output device. Compute a loss or metric for each sample
and average only the values for which `valid` is true.

You can load a checkpoint with any of these policies.

### Keeping audio and video in sync { #samples-stay-in-time }

If part of an audio clip is missing, closing the gap would put the remaining
audio out of sync with the video or transcript. When Forebay detects the
damage, it treats the whole sample as a failure.

| Format | What the reader can detect |
|---|---|
| FLAC, Ogg | Checksums identify damaged audio. |
| MP3, AAC | Missing or unreadable frames cause failures. A damaged frame may still decode to incorrect audio. |
| JPEG, PNG, video | The decoder reports errors, but some damage can appear as incorrect pixels. NVDEC detects more HEVC errors than the CPU decoder. |
| WAV, raw arrays, tokens | A change in file size is detectable. Without a checksum, a change to the bytes can look like a valid value. |

### Find out what failed

The first warning lists the affected samples, files and reasons for that step.
[`pipe.failed_samples()`][forebay.Pipeline.failed_samples] lists failures across
all the steps your loop has received.

These [exceptions](../reference/diagnostics.md#errors) inherit from `RuntimeError`
and include a `samples` list.

- [`StepFailed`][forebay.errors.StepFailed] means Forebay found no readable
  replacement in the eight steps on either side of the failed batch.
- [`TooManyFailures`][forebay.errors.TooManyFailures] means the batch would
  exceed a limit. Forebay withholds it, so resuming retries that step.
- [`ReadFailed`][forebay.errors.ReadFailed] means reads keep failing, for
  example because a store is unreachable.

### When a store is down

Forebay retries temporary read errors with progressively longer waits.
If the store reports that it’s overloaded, Forebay also reduces the number
of requests in flight. A missing object or an access denial counts as a
failed sample immediately.

By default the loop raises `ReadFailed` after 30 minutes of repeated failures,
or after two minutes if the store has never responded. Resuming retries the
undelivered step. [`forebay.tuning.Retry`][forebay.tuning.Retry] takes times in
milliseconds. This example sets a ten-minute timeout.

```python
retry = forebay.tuning.Retry(timeout_ms=600_000, overload_first_wait_ms=1_000)
tuning = forebay.Tuning(io=forebay.tuning.IO(retry=retry))
```

In distributed training, the other ranks wait at the next collective operation.
Set the timeout in `torch.distributed.init_process_group(timeout=...)` long
enough to allow for retries. `pipe.explain()` reports the number of retries
and how long they took.

### Errors in Python sources

An exception in your [`forebay.Python`][forebay.Python] function stops the run
unless you set `on_error=forebay.OnError.REPLACE`. With that setting, Forebay
counts the sample as failed and applies your `on_failure` policy. If the
function fails for every sample in a step, `ZERO` and `REPLACE_OR_ZERO` raise
an error because Forebay can’t infer the shape of the missing result.

## How batches reach the GPU { #threads-lookahead-and-the-hand-over }

Forebay uses native threads to read and decode samples while your model
trains. Reading further ahead can hide a slow request, but every extra
batch needs memory. You can control how much work the pipeline starts and
how many finished batches it keeps.

| setting | default | meaning |
|---|---|---|
| `loader.threads` | this process's share of the cores | decode threads per source |
| `loader.lookahead` | 4 | how many batches ahead to start reading |
| `loader.max_batches_out` | 4 | how many finished batches a source may hold |
| `loader.prefetch` | 2, or 0 with Python stages that hold the GIL | how many batches to collect and pass through `.map` ahead of the loop |
| `loader.placement` | `forebay.options.Placement.ANYWHERE` | the CPU cores the pipeline's threads run on |
| `io.io_limit` | 16 | how many reads run at once to begin with; the engine adapts the number |

They are part of [`forebay.Tuning`][forebay.Tuning]. Set them yourself, or let [`forebay.tune`][forebay.tune] measure them
for your machine ([Tuning](tuning.md)).

In PyTorch, the CPU can queue work on the batch while the GPU finishes writing it.

```python
--8<-- "snippets/model_handover.py"
```

```text
checksum 995.537
{'steps': 8, 'samples': 512} True
```

When you receive the batch, Forebay has already queued a wait on the
current CUDA stream. Operations on that stream will run after the batch is
ready. Forebay can reuse the buffer once you release its tensors and the
queued operations finish.

- **Use the tensors on the current stream**, as in any PyTorch code. For work on another stream, call
  `stream.wait_stream(torch.cuda.current_stream())` first.
- **Use `.clone()` for tensors you want to keep.** A batch that stays alive holds its buffers, and Forebay then has to
  allocate more.
- **A slow loop needs no change.** When the loop is slower than the loader, the loader waits for a free buffer.
  [`pipe.explain()`](explain.md) says which of the two is the limit.

For other libraries and raw pointers, see [Where batches go](../getting-started/outputs.md).
