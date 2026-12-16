# Dataset, Plan, Pipeline

A forebay program has three objects, each with one job. Keeping them apart gives you three things:
forebay reads ahead because it knows every future step, a run resumes at the exact batch it stopped on,
and 1 GPU or 8 see the same samples in the same order.

| object | job | contract |
|---|---|---|
| [`forebay.Dataset`][forebay.Dataset] (or [`forebay.Pack`][forebay.Pack]) | says where the data is | a frozen description; constructing it reads nothing |
| [`forebay.Plan`][forebay.Plan] | says what each step contains: which items, in what order | a frozen, pure function of its arguments that does no IO |
| [`forebay.Pipeline`][forebay.Pipeline] | says how each step is produced and where it goes | immutable: every builder method returns a new pipeline |

```python
import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0)
pipe = (
    forebay.Pipeline(plan)
    .image()
    .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
    .to_torch("cuda:0")
)
```

The [first pipeline](../getting-started/first-pipeline.md) runs this end to end. This page says what
each object guarantees and what you can build on it.

## The plan is a function

You can ask the plan for any step, at any time, on any machine, and get the same answer. Resume,
multi-GPU and lookahead all rest on this.

`Plan` holds everything that decides *what* is read: the source, the global batch size, the seed, the
shuffle ([Shuffling and IO cost](shuffle.md)), the sampling spec ([Sampling and balance](sampling.md))
and the data-parallel rank. The items of step `s` depend on those arguments and `s`, and nothing else.
The machine, the number of threads and what was read before do not matter, and there is no shuffle
buffer with hidden state. The random draws of pipeline stages (crops, flips, augmentation parameters)
are keyed by the sample's draw key, `batch["draw"]`, which folds the plan's seed and the item's use in the
stream into one 64-bit key, so they follow the same rule.

[`Pipeline.plan_view`][forebay.Pipeline.plan_view] plans steps without a GPU and without reading
anything, so the properties are easy to check:

```python
--8<-- "snippets/model_plan_function.py"
```

```text
same arguments, same steps: True
another seed, another order: True
step 2 planned on its own:   True
2 ranks: local batch 32, concatenated == 1-rank batches: True
4 ranks: local batch 16, concatenated == 1-rank batches: True
```

### Exact resume

A resumed run gets exactly the batches the uninterrupted run would have had. For most plans, step `s` can be
planned without planning steps `0 .. s-1`, so resuming means starting at step `s`. Duration buckets and audio
budgets group items by scanning the stream in order, so resuming one replays that scan up to step `s`: planning
only, with no reads, in a time that grows with `s`. [`Pipeline.state_dict`][forebay.Pipeline.state_dict] returns a small dict. It holds the step, the
position in this rank's item stream, and the data-parallel layout that the position belongs to.
[`Pipeline.load_state_dict`][forebay.Pipeline.load_state_dict] continues from that dict, and
[`Pipeline.steps`][forebay.Pipeline.steps] can start at a given step:

```python
--8<-- "snippets/model_resume.py"
```

```text
{'step': 3, 'position': 192, 'ranks': 1, 'rank': 0, 'format': 2, 'plan': 'a2a82aca1fa6b53c', 'data': 'e1ca0345c37250d3'}
resumed run == uninterrupted run: True
steps(start_step=3):             True
```

The state names the *next* step, and carries a fingerprint of the plan with its format version (`format`):
`load_state_dict` raises `ValueError` if the pipeline's plan is not the one the state was saved from. The message
names the parts that differ (the dataset's rows, the sampling rules, the bucket mapping, the batch costs and
limits, the epoch tail policy or a `.python` stage's failure policy) and their fields. A fingerprint of another
format version raises `ValueError` too. Runtime tuning is not part of the plan, so a state resumes under any
[`forebay.Tuning`][forebay.Tuning]. For a forebay
manifest it also names the data the iterator read: the version it opened, even when the dataset was indexed
again while it ran. Resuming after another index changed the rows' data, the same file names with new contents
included, raises `ValueError` too. A copy of the dataset, or a version that only added annotations, resumes. Two
points matter when you checkpoint:

- `state_dict()` reports the progress of the loop being consumed, `for step, batch in pipe.epoch(e)` included,
  so save it with the model at the checkpoint. After `load_state_dict()`, iterating the pipeline starts at the
  saved step, and so does the `pipe.epoch(e)` whose epoch holds it. A fresh iteration otherwise starts at its
  resume point, step 0 or the state loaded, not where an earlier iteration of the same object stopped, and so
  does a pipeline derived from it by a builder call.
- `position` is a position in *this rank's* item stream. It equals `step * local_batch_size` unless unreadable
  items were skipped ([below](#samples-that-cannot-be-read)). `load_state_dict` uses it only when the state
  was saved under the same data-parallel layout (`ranks` and `rank`). Under any other layout it resumes at
  the step, so the whole state can be saved and loaded on any number of GPUs. An audio
  [`Budget`][forebay.Budget] is the exception: its batches depend on the world size, so `load_state_dict`
  refuses its state on another world size.

### Any sample, before training reaches it

The same rule covers the augmentation. A sample's crop, flip and other random draws come from the seed and the
sample, not from anything the run has done, so you can see exactly how an example will look wherever it
appears, even in the last epoch. Two indices address what training receives: a sample's **position**, its
absolute index in the plan's stream of samples (`batch["position"]`), and a batch's **step**,
`position // plan.global_batch_size`.

- [`Pipeline.positions_of(row, epochs=)`][forebay.Pipeline.positions_of] gives the positions at which a dataset
  row is delivered. They come from inverting the plan's shuffle and weights, so finding a row in epoch 89 does not
  walk the 89 epochs before it.
- [`Pipeline.item_at(position)`][forebay.Pipeline.item_at] returns the sample at a position, as training will
  receive it.
- [`Pipeline.batch_at(step)`][forebay.Pipeline.batch_at] returns the batch of a step.

```python
--8<-- "snippets/model_future_sample.py"
```

```text
position: 22911 step: 357
row: 5 image: (3, 64, 64) torch.uint8
the same pixels when asked again: True
```

This helps to check an augmentation policy on the examples you care about, to look at what a model is shown
late in training, or to reproduce the exact batch behind a loss spike from the step in a log. `item_at` and
`batch_at` start the lanes for one batch, so each costs a lane start-up; to look at many steps, iterate
`Pipeline.steps(start_step=)`. Two things can change what a sample looks like. Pixels can differ slightly between
CPU and GPU decoding, so ask the pipeline that trains, with its output call. A read that fails moves the samples
after it in its batch; `item_at` finds the sample by its position. A `.map` or `.python` function that draws its
own random numbers is outside the rule unless it draws them from the sample's draw key with
[`forebay.random.Random`][forebay.random.Random] ([Randomness](randomness.md)).

### Which uses look the same

`Plan(draws=)` says which uses of a row draw the same crop, flip and augmentation parameters: every use afresh
(the default), the repeats within an epoch alike, or every use of the row alike
([Randomness](randomness.md#which-uses-look-the-same)).

### Any number of GPUs

Change the number of GPUs and the training data stays the same. An 8-GPU run and a 1-GPU run of the
same plan see the same samples in the same global order, and a run stopped on 8 GPUs can continue on 2:

```python
--8<-- "snippets/model_resume_ranks.py"
```

```text
{'step': 3, 'position': 24, 'ranks': 8, 'rank': 0}
8 GPUs -> 2 GPUs == uninterrupted: True
```

The loop over ranks stands in for separate processes. Each rank of the 2-GPU run loads the same state and
starts at step 3; the position is ignored, because it counts items in an 8-GPU rank's stream.

The plan's batch size is the *global* batch. Passing `world_size=size, rank=r` to the plan makes this process
rank `r` of `size`. Each rank reads its own contiguous slice of `global_batch_size // world_size` items from every global
batch, so the batch must be divisible by `size`. The ranks' slices concatenate to the same global batch
whatever `size` is, as the first example on this page checks for 2 and 4 ranks.

With a torch `DeviceMesh`, [`forebay.data_parallel`][forebay.data_parallel] returns this process's
`(size, rank)` along the mesh dimensions that shard data. Ranks that differ only along tensor, pipeline or
context dimensions get the same data:

```python
--8<-- "snippets/model_data_parallel.py"
```

```text
rank 0: dp rank 0 of 2, local batch 32, first rows [243, 133, 160]
rank 1: dp rank 0 of 2, local batch 32, first rows [243, 133, 160]
rank 2: dp rank 1 of 2, local batch 32, first rows [222, 146, 253]
rank 3: dp rank 1 of 2, local batch 32, first rows [222, 146, 253]
```

The example runs four CPU processes with the `gloo` backend on a `2 x 2` mesh of `dp` and `tp`.

One process can also drive several GPUs by passing a list of devices to
[`.to_torch`][forebay.Pipeline.to_torch]. With `n` devices in the list, device `i` is data-parallel rank `rank * n + i`, and each
batch is a list of per-device batches.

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

Bucketed batches (image, video and audio buckets, and audio budgets) accept only `WRAP`, because a
bucket's items wait for the bucket to fill.

```python
--8<-- "snippets/model_epochs.py"
```

```text
steps_per_epoch(0) = 3 ; epoch bounds: [(0, 3), (3, 6), (6, 8)]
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
| [`pipe.epoch_bounds(e)`][forebay.Pipeline.epoch_bounds] | the `[first, end)` global steps of epoch `e` |
| [`pipe.steps_per_epoch(e)`][forebay.Pipeline.steps_per_epoch] | the steps of epoch `e` (of epoch 0 for `len`) |
| [`pipe.epoch(e)`][forebay.Pipeline.epoch] | iterates exactly those steps, then stops |
| `for step, batch in pipe` | the continuous stream, forever |

`pipe.epoch(e)` yields the same batches that the continuous stream has at those steps, so a loop over
`pipe.epoch(e)` and a resumed continuous loop agree. Some sampling specs, such as `RepeatFactor` and window
plans, give epochs of different lengths ([Sampling and balance](sampling.md)). Ask for each epoch's bounds
rather than assuming one length.

!!! warning "Budget batching"
    [`forebay.Budget`][forebay.Budget] sizes batches by a budget instead of a count. Under it,
    `epoch_bounds` and `steps_per_epoch` count steps of the full `Plan.global_batch_size` size, not the
    variable batches, so their counts are far too small. Count steps with `plan_view` instead
    ([Sampling and balance](sampling.md#budget-batching)).

## What a batch contains

Iterating yields `(step, batch)`. `batch` is a dict with three kinds of entries:

1. **The lane's outputs** are the decoded data, such as `image` for the image lane.
2. **Dataset columns** come when you ask for them. `label` always comes with the image and video lanes,
   and [`Pipeline.fields`][forebay.Pipeline.fields] adds others. A number or bool column arrives in the dtype it
   was written with, so an `int64` ID stays exact. An integer or bool column with missing values arrives with
   0 at each missing value, beside a bool mask `batch[forebay.keys.is_null_of(name)]` (`<name>_is_null`) that is
   True there; a float column's missing values are NaN. String columns arrive as `int64` category codes, and `pipe.attributes().names[...]` holds the names.
   Codes number the sorted values, so they do not depend on row order: a dataset and its primed dataset
   code a class the same way.
3. **Metadata** says where each item came from. `row` is the dataset row, `position` is the position in
   the item stream and `epoch` is each item's epoch. `failures` and `skipped` count unreadable samples
   ([below](#samples-that-cannot-be-read)). Lanes add their own keys, such as `crop` (the crop box in source
   pixels) and `flip` when the dataset records image sizes, `start` (video), and `unit`, `bucket` and `length`
   (audio).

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

[`pipe.batch_schema()`][forebay.Pipeline.batch_schema] describes the next batch without changing the pipeline's
position, so you can check a recipe before training. Data arrays are tensors of the output library, on the device. The small per-sample metadata (`row`,
`position`, `epoch`) stays on the host as int64 NumPy arrays, whatever the output library. Stages modify entries or add them. For example, `.transform` changes
`image`, `.mixup` mixes `image` and adds soft targets in `target`, `.heatmaps` adds `heatmap`, and `.text`
can add tokens. The reference for each method lists what it adds.

[`forebay.keys`][forebay.keys] lists every key forebay writes: the metadata every batch carries
([`Meta`][forebay.keys.Meta]) and each lane's own keys ([`ImageKey`][forebay.keys.ImageKey],
[`TokenKey`][forebay.keys.TokenKey], ...). The members are strings, so `batch["row"]` and
`batch[forebay.keys.Meta.ROW]` are the same entry. A pipeline reserves the keys of its lanes: a dataset column,
a `.fields(...)` name or a stage output with the same name is refused when the pipeline is built, and a `.map`
may change data entries but fails on its first batch if it removes or replaces one of forebay's keys.

`batch["row"]` is the key back to your own data: use it to index a side table.

The keys of each lane:

| lane | entries |
|---|---|
| `.image` | `image`, `label`, `crop`, `row`, `position`, `failures`, `skipped`; `flip`, `unit` (image clips), `bucket`, `image_size` (short-edge crops) when the options call for them |
| `.video` | `video`, plus `audio` with `.audio` and each attached tensor with its `<name>_len` row counts (see [features with the clip](../guides/video.md#features-with-the-clip)), `label`, `row`, `position`, `start`, `frame`, `crop`, `unit`, `bucket`, `short`, `failures`, `skipped`, `replaced` |
| `.audio` (no video) | `audio`, `length`, `row`, `position`, `bucket`, `failures`, `replaced` |
| `.tensor` | one entry per named column, `row`, `position`, `failures` (`<name>_len` for ragged columns) |
| `.patches` | `image` (the patches), `label`, `row`, `position`, `class`, `centre`, `start`, `failures`, `replaced` |
| `.python` | whatever your function returns, collated; see [`Pipeline.python`][forebay.Pipeline.python] |

## Samples that cannot be read

A dataset of a million files has broken ones. By default one bad file does not stop a run: forebay
keeps going and counts what it could not read.

- A sample whose bytes cannot be read or decoded is replaced, whole, by another sample of the same batch: the next
  one that succeeded, wrapping around. Every output of the slot comes from the substitute (pixels or tensors,
  label, fields, `row`, `position`, `epoch` and `draw`), so slot i of every output is one sample. A clip is one
  sample: a video clip that fails, or an image clip with a frame that fails, takes another clip with its frames,
  audio and features. An audio clip takes another clip's samples and length, and a 3-D patch another patch's image,
  label, class, centre and start. It is counted once in `batch["failures"]`. A step whose every sample failed has nothing to
  copy: by default it raises (see [A step whose every sample failed](#a-step-whose-every-sample-failed)).
- An item the plan cannot read at all is skipped, and the batch is filled from the items after it. It is
  counted in `batch["skipped"]`. This is the one case where `position` falls behind `step * local_batch_size`.

The batch size never changes. To stop a run that is consuming bad data, set a failure limit on the output.
`max_failures` limits the total, and `max_failure_rate` limits the share of delivered samples, checked once
1,000 samples have been delivered. Either raises a `RuntimeError` once it is exceeded.

```python
--8<-- "snippets/model_failures.py"
```

```text
step 0: failures 2, skipped 0, image (64, 3, 64, 64)
step 1: failures 1, skipped 0, image (64, 3, 64, 64)
step 2: failures 3, skipped 0, image (64, 3, 64, 64)
step 0: failures 2, skipped 0, image (64, 3, 64, 64)
raised: forebay: 3 failed samples in 128 delivered exceeds max_failures=2
```

The limits are checked as batches arrive, against the totals with the batch being checked, so the error surfaces
in your training loop. The batch that exceeds a limit is not delivered: `state_dict()` still names its step and
`stats()` does not count it, so a run resumed from that checkpoint makes the same step next. A `.map` that raises
leaves the checkpoint the same way. Three caveats:

- **No limit is set by default.** A dataset that is entirely broken therefore trains on repeated copies of
  the few samples that loaded, without an error. Only a step in which every sample fails raises. Set
  `max_failures` or `max_failure_rate` for real runs, and check
  [`pipe.explain()`][forebay.Pipeline.explain], which reports the lanes' failure counters.
- A multi-lane batch (image columns with tensors, two image columns, or several cameras) resolves failures
  across its lanes. A sample that cannot be read or decoded in any lane is replaced, whole, in every lane, and
  counts once; an image beside other lanes keeps its slot when its bytes cannot be read, so the samples after it
  keep their positions. Before any replacement the lanes' rows, positions, epochs and draw keys (and a camera's
  clip unit) are compared slot by slot, and a step on which they differ (cameras that read different clips)
  raises before it is delivered, leaving the checkpoint at that step.
- [`forebay.OnError`][forebay.OnError] applies only to [`Pipeline.python`][forebay.Pipeline.python].
  `RAISE` (the default) raises your function's exception. `REPLACE` counts it as a failure and fills the
  slot like any other failure.

### A step whose every sample failed

`to_torch(failed_step=)` (and the same argument of `to_jax`, `to_dlpack` and `to_numpy`) chooses what such a step
does:

- [`forebay.FailedStep.RAISE`][forebay.FailedStep], the default, raises a `RuntimeError` at that step. The message
  names the step and `failed_step=`.
- `forebay.FailedStep.DELIVER` delivers the step. Every output keeps its declared shape. Each failed sample's payload
  is zeros: pixels, frames, tensors and audio are zeros, ragged and list outputs are empty (their lengths are 0), and
  patches hold the pad value. Its slot keeps the identity of the sample the plan put there: `row`, `position`,
  `epoch`, `draw`, `label` and the dataset fields. `batch["failures"]` counts each failed sample once, so
  `max_failures` and `max_failure_rate` still apply.

Either way the step keeps its number, so every rank delivers the same steps, and `state_dict()` and checkpoints
work as for any other step. The setting does not change which samples a step holds, so it is not part of the
plan's fingerprint: a checkpoint resumes under either setting.

Beside other lanes (images with tensor columns, several cameras), a sample counts as failed when it fails in any
lane, and the step is lost when no sample survived in every lane. A delivered lost step then zeroes the failed
samples' payload in every lane. [`Pipeline.python`][forebay.Pipeline.python] has no declared outputs to zero, so a
step whose every sample made the function fail raises under either setting.

## Lanes, stages and outputs

A pipeline is built in three parts, normally in this order. Each part has one job, so you can swap the
output library or add a stage without touching how data is read.

| part | what it does | methods |
|---|---|---|
| **lane** | reads and decodes the plan's items into the batch's arrays, on native threads | [`.image`][forebay.Pipeline.image], [`.video`][forebay.Pipeline.video], [`.audio`][forebay.Pipeline.audio], [`.patches`][forebay.Pipeline.patches], [`.tensor`][forebay.Pipeline.tensor], [`.python`][forebay.Pipeline.python] |
| **stages** | transform the whole batch, in the order you call them | [`.transform`][forebay.Pipeline.transform], [`.mosaic`][forebay.Pipeline.mosaic], [`.mixup`][forebay.Pipeline.mixup], [`.kernel`][forebay.Pipeline.kernel], [`.heatmaps`][forebay.Pipeline.heatmaps], [`.text`][forebay.Pipeline.text], [`.offsets`][forebay.Pipeline.offsets], [`.map`][forebay.Pipeline.map] |
| **output** | hands the batch to a library and sets the loader knobs | [`.to_torch`][forebay.Pipeline.to_torch], [`.to_jax`][forebay.Pipeline.to_jax], [`.to_dlpack`][forebay.Pipeline.to_dlpack], [`.to_numpy`][forebay.Pipeline.to_numpy] |

A *lane* is the part that touches the dataset. It receives the plan's rows and returns decoded arrays.
Calling `.image` again on another column adds a second image lane over the same plan, for a frame pair.
Calling `.video` again on other columns adds more cameras in the same way. The lanes' batches are merged.

A *stage* never touches storage. It takes the batch dict and returns one, usually on the GPU and on the
whole batch at once: each augmentation is a fused kernel, not a Python call per sample. `.map` is the
escape hatch, and your function receives the batch dict.

The *output* picks the array library. Everything before it is the same for every output.

!!! note "One plan, one dataset"
    A pipeline's lanes share the plan, so they read the same items in the same order. If your sample is a
    pair or a group drawn from different tables, make it one dataset with several columns
    ([Getting data in](../guides/ingest.md)). Do not keep several pipelines in step by hand.

## Threads, lookahead and the hand-over

forebay has no worker processes: there is nothing to fork and no dataset copy per worker. Native
threads read and decode, and the consumer is your training loop. A few runtime knobs size this
machinery:

- `threads` is the number of decode and worker threads per lane. By default it is this process's share of
  the machine's cores.
- `lookahead` is how many batches the planner runs ahead (default 4). Because the plan is a function,
  forebay already knows step `s + 4` and issues its reads early, merged by the read scheduler.
- `max_batches_out` is how many finished batches the lanes hold out at once (default 4), which is the size
  of the buffer pool. A loop that keeps more batches grows the pool rather than stall.
- `io_limit` is the number of concurrent IO requests (default 16).
- `prefetch` is how many batches are gathered, and passed through `.map` stages, ahead on helper
  threads (default 2, or 0 when the pipeline has Python stages that hold the GIL; `.text` with a
  `forebay.text.Tokenizer` releases it).

These knobs live in a [`forebay.Tuning`][forebay.Tuning], which the output call takes: `io_limit` in its
`io` section, the others in its `loader` section. Set them by hand or measure them for the machine with
[`forebay.tune`][forebay.tune] ([Tuning](tuning.md)).

The hand-over never makes the CPU wait for the GPU, so your loop keeps queueing work. Each batch has a *ready event* recorded on the
stream that produced it. When you read `batch["image"]`, forebay makes **your current CUDA stream wait on
that event** and returns the tensor zero-copy through DLPack. The loop below therefore queues work behind
the batch without synchronising. forebay recycles the buffer only after the work queued on it so far is
done.

```python
--8<-- "snippets/model_handover.py"
```

```text
checksum 993.812
{'steps': 8, 'samples': 512} True
```

This has four consequences:

- Use the tensors on the current stream, as in any torch code. If you move them to another stream, order
  that stream against the current one yourself (`stream.wait_stream(torch.cuda.current_stream())`).
- A batch's buffers go back to the lane's pool when its tensors are freed. Keeping batches alive, for
  example in a list of tensors or for gradient accumulation, ties the buffers up: when the loop holds all of
  them and asks for the next batch, the lane makes another buffer. Call `.clone()` on what you keep to keep
  that memory out of the pool.
- [`to_dlpack`][forebay.Pipeline.to_dlpack] and raw pointers give you the stream protocol directly
  ([Where batches go](../getting-started/outputs.md)).
- If your loop consumes batches more slowly than forebay produces them, the lanes block on a free buffer
  and sit idle. [`pipe.explain()`](explain.md) tells you whether the loader or the loop was the
  bottleneck.
