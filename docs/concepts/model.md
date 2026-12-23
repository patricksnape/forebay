# Dataset, Plan, Pipeline

A forebay program has three objects, each with one job. Keeping them apart gives you three things:
forebay reads ahead because it knows every future step, a run resumes at the exact batch it stopped on,
and 1 GPU or 8 see the same samples in the same order.

| object | job | contract |
|---|---|---|
| [`forebay.Dataset`][forebay.Dataset] (or [`forebay.Pack`][forebay.Pack]) | says where the data is | a frozen description; constructing it reads no data |
| [`forebay.Plan`][forebay.Plan] | says what each step contains: which samples, in what order, and which piece of which row each sample is | a frozen, pure function of its arguments that does no IO |
| [`forebay.Pipeline`][forebay.Pipeline] | says how each step is produced and where it goes: the sources that read the plan's samples, the stages and the output | immutable: every builder method returns a new pipeline |

```python
import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0)
pipe = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
    .to_torch("cuda:0")
)
```

The [first pipeline](../getting-started/first-pipeline.md) runs this end to end. This page says what
each object guarantees and what you can build on it.

## What a sample is

By default a sample is one row of the dataset. `Plan(units=)` makes it a piece of a row instead, and the plan
works out every piece from the dataset's manifest and media indexes alone:

| `Plan(units=)` | one sample is |
|---|---|
| [`forebay.Rows()`][forebay.Rows] (default) | a row, or a region of one (`Rows(within=, crop=)`) |
| [`forebay.Clips(...)`][forebay.Clips] | a window along a row's time axis: a clip of a video, or of frames stored as image rows |
| [`forebay.Spans(...)`][forebay.Spans] | a window of a row's audio |
| [`forebay.Boxes(...)`][forebay.Boxes] | a box of a row's volume |
| [`forebay.Grid(...)`][forebay.Grid] | a window of a grid over an array |
| [`forebay.TokenWindows(n)`][forebay.TokenWindows] | a window of the token stream, or whole documents packed into one |

`Plan(batching=)` groups samples into batches: [`forebay.Buckets`][forebay.Buckets] of similar shapes or durations,
or a [`forebay.Budget`][forebay.Budget] of audio seconds. Because both belong to the plan, `plan.samples(e)`,
`plan.steps(e)` and [`plan.view()`][forebay.Plan.view] count and list every sample before any source exists.

The sources given to `forebay.Pipeline(plan, *sources)` say what a column is and decode the piece of each row the
plan names. A source that cannot read the plan's unit raises when the pipeline is built and names the `units=` it
needs.

## The plan is a function

You can ask the plan for any step, at any time, on any machine, and get the same answer:

```python
--8<-- "snippets/model_plan_function.py"
```

```text
step 1000 starts with rows [42, 149, 13, 172, 156, 21]
```

The samples of a step depend only on the plan's arguments and the step number. The plan's arguments are the
dataset, the batch size, the seed, the shuffle ([Shuffling and IO cost](shuffle.md)), the sampling rules
([Sampling and balance](sampling.md)) and the rank. The number of threads, the machine and earlier reads make no
difference, and there is no shuffle buffer with hidden state.

Crops, flips and other random choices follow the same rule, because each sample's randomness comes from the seed and
its place in the plan ([Randomness](randomness.md)). Resuming, multi-GPU training and reading ahead all build on this.

### Exact resume

A resumed run gets exactly the batches that the uninterrupted run would have had. Save
[`state_dict()`][forebay.Pipeline.state_dict] with your model, and give it to
[`load_state_dict()`][forebay.Pipeline.load_state_dict] in the new process:

```python
--8<-- "snippets/model_resume.py"
```

```text
saved; the next step is 3
resumed at step 3
```

The state describes the last batch that your loop received, so batches that forebay prepared ahead are not skipped.
`pipe.epoch(e)` works the same way: after loading, the epoch that holds the saved step continues from it.

**What may change between saving and loading.** You can change the number of GPUs, the [`Tuning`][forebay.Tuning] and
the location of the dataset. You can also add annotations. An audio [`Budget`][forebay.Budget] is the exception: its
batches depend on the number of ranks, so its state loads only on the same number.

**What must stay the same.** The plan, the dataset's rows and their data, and the settings that decide which samples
share a batch. The state holds a fingerprint of these. If something differs, `load_state_dict` raises a `ValueError`
that names it. It also refuses a state whose fingerprint has another format version.

**How long resuming takes.** Most plans start directly at the saved step. Duration buckets and audio budgets have to
plan all earlier steps again, without reading them, which takes longer the later the step is.

The state also records `position`, the place in this rank's stream of samples. It differs from
`step * local_batch_size` only if unreadable samples were skipped ([below](#samples-that-cannot-be-read)), and it is
used only when you resume with the same number of ranks.

### Any sample, before training reaches it

Because augmentation is part of the plan, you can see how an example will look wherever it appears, even in the last
epoch:

```python
--8<-- "snippets/model_future_sample.py"
```

```text
position: 22911 step: 357
row: 5 image: (3, 64, 64) torch.uint8
the same pixels when asked again: True
```

Use this to check an augmentation on the examples you care about, or to look at the batch behind a loss spike.

| call | returns |
|---|---|
| [`pipe.positions_of(row, epochs=)`][forebay.Pipeline.positions_of] | where a dataset row is delivered |
| [`pipe.item_at(position)`][forebay.Pipeline.item_at] | the sample at a position, as training will receive it |
| [`pipe.batch_at(step)`][forebay.Pipeline.batch_at] | the whole batch of a step |

A sample's *position* is its index in the plan's whole stream, which is also in `batch["position"]`. Its *step* is
`position // plan.global_batch_size`.

Three things can make the result differ from training:

- CPU and GPU decoders can differ slightly, so ask the pipeline that you train with, output included.
- A sample that cannot be read is replaced by another of its batch.
- Your own `.map` and `forebay.Python` functions follow the plan only if they take their random numbers from
  [`forebay.random.Random`][forebay.random.Random].

`item_at` and `batch_at` start the pipeline for a single batch. To look at many steps, iterate
`pipe.steps(start_step=...)`.

### Which uses look the same

`Plan(draws=)` says which uses of a row draw the same crop, flip and augmentation parameters: every use afresh
(the default), the repeats within an epoch alike, or every use of the row alike
([Randomness](randomness.md#which-uses-look-the-same)).

### Any number of GPUs

`global_batch_size` is the batch over all GPUs. Give each process its rank, and it reads its own equal share of every
global batch. The same samples reach the model at each step on 1 GPU or on 8, so a run can also continue on another
number of GPUs:

```python
--8<-- "snippets/model_resume_ranks.py"
```

```text
8 ranks: 8 samples each; stopped after step 2
rank 0 of 2: 32 samples, from step 3
rank 1 of 2: 32 samples, from step 3
```

The loop over ranks stands in for separate processes. The batch size must be divisible by the number of ranks.

With a torch `DeviceMesh`, [`forebay.data_parallel`][forebay.data_parallel] returns the size and rank to use. Processes
that differ only along a tensor, pipeline or context dimension get the same data. This example runs four processes on a
`2 x 2` mesh of `dp` and `tp`:

```python
--8<-- "snippets/model_data_parallel.py"
```

```text
rank 0: dp rank 0 of 2, local batch 32, first rows [243, 133, 160]
rank 1: dp rank 0 of 2, local batch 32, first rows [243, 133, 160]
rank 2: dp rank 1 of 2, local batch 32, first rows [222, 146, 253]
rank 3: dp rank 1 of 2, local batch 32, first rows [222, 146, 253]
```

One process can also drive several GPUs, with a list of devices in [`.to_torch`][forebay.Pipeline.to_torch]. Each step
then yields a list of batches, one per device ([Multi-GPU](../guides/multi-gpu.md#one-process-several-gpus)).

## Epochs

The plan is a stream of steps. When an epoch's length is not a multiple of the global batch, the plan's
[`forebay.Last`][forebay.options.Last] setting decides what happens at the epoch's end:

| `Plan(last=)` | the epoch's last step | every item once per epoch | every batch full |
|---|---|---|---|
| `forebay.Last.WRAP` (default) | continues into the next epoch's first items; a step belongs to the epoch of its first item | yes | yes |
| `forebay.Last.DROP` | is skipped, so up to `batch - 1` items sit out the epoch (a different few each epoch when shuffled) | no | yes |
| `forebay.Last.PARTIAL` | is a smaller batch that holds only the epoch's remaining items | yes | no |

Use `WRAP` for training: no item is lost and no step is short. Use `PARTIAL` for exact evaluation: one
pass covers every item exactly once. Each batch's `epoch` entry holds its items' epochs.

On a data-parallel plan, a `PARTIAL` step's items fill the start of its global batch. Ranks then get
unequal shares of the last step, and some may get an empty batch. To combine metrics, sum the per-rank
counts rather than averaging per-rank means.

Bucketed batches (`Plan(batching=forebay.Buckets(...))`) accept only `WRAP`, because a bucket's items wait for
the bucket to fill. An audio [`Budget`][forebay.Budget] takes `WRAP` or `PARTIAL`: with `PARTIAL` an epoch's
leftover clips arrive as smaller batches.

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

| call | gives |
|---|---|
| [`plan.epoch_bounds(e)`][forebay.Plan.epoch_bounds] | the `[first, end)` global steps of epoch `e` |
| [`plan.steps(e)`][forebay.Plan.steps] | the steps of epoch `e` (of epoch 0 for `len`) |
| [`plan.samples(e)`][forebay.Plan.samples] | the samples of epoch `e`, over every rank |
| [`pipe.epoch(e)`][forebay.Pipeline.epoch] | iterates exactly those steps, then stops |
| `for step, batch in pipe` | the continuous stream, forever |

`pipe.epoch(e)` yields the same batches that the continuous stream has at those steps, so a loop over
`pipe.epoch(e)` and a resumed continuous loop agree. Some sampling specs, such as `RepeatFactor` and window
plans, give epochs of different lengths ([Sampling and balance](sampling.md)). Ask for each epoch's bounds
rather than assuming one length.

Under a [`forebay.Budget`][forebay.Budget], which sizes batches by seconds of audio instead of a count, the counts
follow the batches the budget packs ([Sampling and balance](sampling.md#budget-batching)).

## What a batch contains

Iterating yields `(step, batch)`. `batch` is a dict with three kinds of entries:

- **Decoded data**, such as `image`, from the source that reads it.
- **Columns of the dataset**, such as `label`, from [`forebay.Fields`][forebay.Fields].
- **Metadata**, such as `row`, the dataset row of each sample. Use it to look up your own tables.

```python
--8<-- "snippets/model_batch.py"
```

```text
key       kind   type       dtype      shape                 device
crop      array  Tensor     float32    (8, 4)                cpu
image     array  Tensor     uint8      (8, 3, 16, 16)        cuda:0
label     array  Tensor     int64      (8,)                  cuda:0
position  array  ndarray    int64      (8,)                  cpu
row       array  ndarray    int64      (8,)                  cpu
flip      array  Tensor     bool       (8,)                  cpu
failures  count  int
skipped   count  int
epoch     array  ndarray    int64      (8,)                  cpu
draw      array  ndarray    int64      (8,)                  cpu
kind      array  Tensor     int64      (8,)                  cuda:0
quality   array  Tensor     float64    (8,)                  cuda:0
['cat', 'dog', 'fox', 'owl']
```

Data arrays are on the output device, in the output library's type. `row`, `position`, `epoch` and `draw` are always
NumPy arrays on the host. [`pipe.batch_schema()`][forebay.Pipeline.batch_schema] prints the same description for any
pipeline, without changing its position.

**Columns keep their stored type**, so an int64 ID stays exact. Text columns arrive as codes, and
`pipe.plan.attributes().names[column]` holds the names. Codes number the sorted values, so they do not depend on the order of
the rows. [`forebay.Fields`][forebay.Fields] describes how missing values arrive.

**Stages add or change entries.** `.transform` changes `image`, `.mixup` adds `target`, and `.heatmaps` adds `heatmap`.

**Names that forebay writes are reserved.** A column or stage output with such a name is refused when the pipeline is
built, and a `.map` function must not remove or replace these entries. [`forebay.keys`][forebay.keys] lists them all.
Each source writes:

| source | entries, besides `row`, `position`, `epoch` and `draw` |
|---|---|
| `forebay.Image` | `image`, `crop`, `failures`. Depending on the plan and the transforms: `flip`, `unit`, `bucket`, `image_size` |
| `forebay.Video` | `video`, `start`, `frame`, `crop`, `unit`, `bucket`, `short`, `failures`, `replaced`. With `audio=`: `audio`; with a [`forebay.Tensor`](../guides/video.md#features-with-the-clip) beside it: each tensor with its `<name>_len` |
| `forebay.Audio` | `audio`, `length`, `bucket`, `failures`, `replaced` |
| `forebay.Fields` | each column you name, such as `label` |
| `forebay.Tensor` | each column, `failures`. With `pad=`: `<name>_len`. Under `Boxes`: `class`, `centre`, `start`, `replaced` |
| `forebay.Python` | what your function returns |

## Samples that cannot be read

A dataset of a million files has broken ones, and a disk can damage one during a run. Neither stops the run: a damaged,
missing or truncated file, a file whose size changed since it was indexed, and a lost shard of tokens each cost the
samples they hold, and training goes on. A run that loses too many stops:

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

!!! note "The default limit is 10%"
    A run stops when more than 10% of its newest samples failed, and warns at 1%. The newest are the last 5,000 to
    10,000, so a disk that fails late in a long run is noticed. Set the limit with `max_failure_rate` (the warning comes
    at a tenth of it), or as a number of samples with `max_failures`. Runs shorter than 1,000 samples have no rate.
    [`pipe.explain()`][forebay.Pipeline.explain] also reports failures.

A sample that cannot be read or decoded keeps its place in the batch, so the batch size, the other samples and all later
steps stay as planned. `batch["failures"]` counts such samples. `on_failure=`, an argument of every `to_*` method, chooses
what takes the place:

| `on_failure=` | a failed sample | a step whose every sample failed | use it for |
|---|---|---|---|
| [`OnFailure.REPLACE`][forebay.OnFailure], the default | is replaced by another sample of its batch | is replaced by the batch of a step nearby | training |
| `OnFailure.REPLACE_OR_ZERO` | is replaced by another sample of its batch | is delivered with its data set to zero | training that masks its loss |
| `OnFailure.ZERO` | has its data set to zero | is delivered with its data set to zero | evaluation |

- **Replaced** means the whole sample: its data, label, `row`, start time and all other entries. In a pipeline with several
  sources, a sample that fails in one source is replaced in all of them.
- **A step nearby** is the closest one that can be read, before or after. Its batch is as that step has it, from every
  source and after every map. The plan decides which step it is, so a resumed run takes the same one.
- **Set to zero** covers the data of every source. `row`, `label` and the other columns keep the sample's own values.

With `REPLACE_OR_ZERO` and `ZERO`, every batch has `batch["valid"]`
([`forebay.keys.Meta.VALID`][forebay.keys.Meta.VALID]). It is a bool array on the output device with one value per
sample, like the label, and is False for each sample set to zero. Compute the loss or the metric per sample, and average
it over the samples whose `valid` is True.

A checkpoint can be loaded under any of the three settings.

### Samples stay in time

A sample is delivered whole or not at all. Its picture, sound, tensors and tokens are always of one row and one start time,
whatever was damaged. forebay never leaves a damaged part out and moves up what follows it, which would part a sound from
its transcript or its picture: such a sample fails.

What damage is noticed depends on the format:

| Format | Noticed |
|---|---|
| FLAC, Ogg | all damage to the audio: both have checksums |
| MP3, AAC | missing or unreadable frames. A frame whose contents are damaged can sound wrong, in its place |
| JPEG, PNG, video | what the decoder reports. Slight damage can pass as wrong pixels, in their place. NVDEC notices more in HEVC video than the CPU decoder does |
| WAV, raw arrays, tokens | a file of another size. Neither has a checksum, so changed bytes read as other values |

### Find out what failed

The loop warns once, at its first failed sample. The warning names the samples of that step, with the file and the
reason. [`pipe.failed_samples()`][forebay.Pipeline.failed_samples] lists the failures of all steps delivered so far.

The errors are in [`forebay.errors`](../reference/diagnostics.md#errors). Each is a `RuntimeError` with a `samples` list:

- [`StepFailed`][forebay.errors.StepFailed]: every sample of a step failed, and of the eight steps on either side.
- [`TooManyFailures`][forebay.errors.TooManyFailures]: a limit was exceeded. The batch that exceeds it is not delivered.
  `state_dict()` still names its step, so a resumed run tries it again.
- [`ReadFailed`][forebay.errors.ReadFailed]: reads keep failing, as when a store is unreachable.

### When a store is down

A store that fails for a while does not cost samples. A read of a remote store that fails is sent again, with growing waits,
and the loop waits for it. After 30 minutes of failures the loop raises `ReadFailed`, or after two for a store
that has not answered yet. A checkpoint resumes at the step that
was not delivered. A missing object or refused access fails at once and counts as a failed sample.

When the store answers that it is overloaded, forebay waits longer between attempts and sends fewer requests at once.
[`forebay.tuning.Retry`][forebay.tuning.Retry] sets the times, in milliseconds:

```python
retry = forebay.tuning.Retry(timeout_ms=600_000, overload_first_wait_ms=1_000)
tuning = forebay.Tuning(io=forebay.tuning.IO(retry=retry))
```

In distributed training, the other ranks wait at their next collective meanwhile, and PyTorch ends them after its own
timeout (10 minutes with NCCL by default). Raise it to match: `torch.distributed.init_process_group(timeout=...)`.

`pipe.explain()` reports how many reads were sent again and how long they waited.

In [`forebay.Python`][forebay.Python], an exception in your function stops the run, unless you pass
`on_error=forebay.OnError.REPLACE`. The sample then counts as failed, and `on_failure=` applies to it. A step in which the
function failed on every sample raises under `ZERO` and `REPLACE_OR_ZERO`, because the shape of its result is not known.

## Sources, stages and outputs

A pipeline is built in three parts, in this order. Each part has one job, so you can swap the
output library or add a stage without touching how data is read.

| part | what it does | API |
|---|---|---|
| **sources** | read and decode the piece of each row the plan names into the batch's arrays, on native threads | `forebay.Pipeline(plan, *sources)`: [`Image`][forebay.Image], [`Video`][forebay.Video], [`Audio`][forebay.Audio], [`Tokens`][forebay.Tokens], [`Text`][forebay.Text], [`Tensor`][forebay.Tensor], [`Fields`][forebay.Fields], [`Bytes`][forebay.Bytes], [`Python`][forebay.Python] |
| **stages** | transform the whole batch, in the order you call them | [`.transform`][forebay.Pipeline.transform], [`.mosaic`][forebay.Pipeline.mosaic], [`.mixup`][forebay.Pipeline.mixup], [`.kernel`][forebay.Pipeline.kernel], [`.heatmaps`][forebay.Pipeline.heatmaps], [`.map`][forebay.Pipeline.map] |
| **output** | hands the batch to a library and sets the loader knobs | [`.to_torch`][forebay.Pipeline.to_torch], [`.to_jax`][forebay.Pipeline.to_jax], [`.to_dlpack`][forebay.Pipeline.to_dlpack], [`.to_numpy`][forebay.Pipeline.to_numpy] |

A *source* is the part that touches the dataset. It says what a column is (an image, a video, audio, tokens, an
array) and decodes the piece of each row the plan names. A second `forebay.Image` of another column reads a second
image of the same samples, for a frame pair; a second `forebay.Video` reads another camera's clips at the same times. Each source delivers its
output under its `name=`, by default its column (`"video"`, `"audio"` and `"tokens"` for those sources); two sources
of one key raise, so a second camera takes a `name=` of its own.
A column that follows an image's geometry, such as a mask or keypoints, says so on its source:
`forebay.Tensor("mask", role=forebay.Role.MASK, belongs_to="image")`. The sources' batches are merged.

A *stage* never touches storage. It takes the batch dict and returns one, usually on the GPU and on the
whole batch at once: each augmentation is a fused kernel, not a Python call per sample. `.map` is the
escape hatch, and your function receives the batch dict.

The *output* picks the array library. Everything before it is the same for every output.

!!! note "One plan, one dataset"
    A pipeline's sources share the plan, so they read the same samples in the same order. If your sample is a
    pair or a group drawn from different tables, make it one dataset with several columns
    ([Getting data in](../guides/ingest.md)). Do not keep several pipelines in step by hand.

## Threads, lookahead and the hand-over

forebay has no worker processes. Native threads read and decode batches ahead of your training loop, which only collects
them. These settings size and place this work:

| setting | default | meaning |
|---|---|---|
| `loader.threads` | this process's share of the cores | decode threads per source |
| `loader.lookahead` | 4 | how many batches ahead to start reading |
| `loader.max_batches_out` | 4 | how many finished batches a source may hold |
| `loader.prefetch` | 2, or 0 with Python stages that hold the GIL | how many batches to collect and pass through `.map` ahead of the loop |
| `loader.placement` | `forebay.Placement.ANYWHERE` | the CPU cores the pipeline's threads run on |
| `io.io_limit` | 16 | how many reads run at once to begin with; the engine adapts the number |

They are part of [`forebay.Tuning`][forebay.Tuning]. Set them yourself, or let [`forebay.tune`][forebay.tune] measure them
for your machine ([Tuning](tuning.md)).

The CPU never waits for the GPU when a batch is handed over, so your loop can keep queueing work:

```python
--8<-- "snippets/model_handover.py"
```

```text
checksum 995.537
{'steps': 8, 'samples': 512} True
```

When your loop receives a batch, forebay makes **your current CUDA stream** wait until the batch is ready. Work that you
queue on that stream then runs after it, with no synchronisation in your code. The batch's memory is reused once you have
released its tensors and the work you queued on them is done. In practice:

- **Use the tensors on the current stream**, as in any PyTorch code. For work on another stream, call
  `stream.wait_stream(torch.cuda.current_stream())` first.
- **Use `.clone()` for tensors you want to keep.** A batch that stays alive holds its buffers, and forebay then has to
  allocate more.
- **A slow loop needs no change.** When the loop is slower than the loader, the loader waits for a free buffer.
  [`pipe.explain()`](explain.md) says which of the two is the limit.

For other libraries and raw pointers, see [Where batches go](../getting-started/outputs.md).
