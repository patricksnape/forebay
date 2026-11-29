# Dataset, Plan, Pipeline

A forebay program has three objects. Each has one job and one contract, and keeping them apart is what
lets forebay plan ahead, resume exactly and give the same batches on any number of GPUs.

| object | job | contract |
|---|---|---|
| [`forebay.Dataset`][forebay.Dataset] (or [`forebay.Pack`][forebay.Pack]) | says where the data is | a frozen description; constructing it reads nothing |
| [`forebay.Plan`][forebay.Plan] | says what each step contains: which items, in what order | a frozen, pure function of its arguments; does no IO |
| [`forebay.Pipeline`][forebay.Pipeline] | says how each step is produced and where it goes | immutable: every builder method returns a new pipeline |

```python
import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), batch=64, seed=0)
pipe = forebay.Pipeline(plan).image(size=64).to_torch("cuda:0")
```

The [first pipeline](../getting-started/first-pipeline.md) shows this end to end. This page is about
what each object guarantees.

## The plan is a function

`Plan` holds everything that decides *what* is read: the source, the global batch size, the seed, the
shuffle ([Shuffling and IO cost](shuffle.md)), the sampling spec ([Sampling and balance](sampling.md))
and the data-parallel `rank`. The items of step `s` are a function of those arguments and `s`, and of
nothing else: not the machine, the number of threads, the state of a shuffle buffer or what was read
before. There is no shuffle buffer. The draws that pipeline stages make (crops, flips, augmentation
parameters) are seeded from the plan's seed and the item's position in the stream, so they follow the
same rule.

Everything below follows from that. `Pipeline.plan_view` plans steps without a GPU and without
reading anything, which makes the properties easy to check:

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

Because step `s` can be planned without planning steps `0 .. s-1`, resuming is starting there.
[`Pipeline.state_dict`][forebay.Pipeline.state_dict] is a small dict (the step, the position in this
rank's item stream, and the data-parallel layout `ranks`, `rank` the position belongs to), and [`Pipeline.load_state_dict`][forebay.Pipeline.load_state_dict] or
[`Pipeline.iter`][forebay.Pipeline.iter]`(start_step=)` continues from it:

```python
--8<-- "snippets/model_resume.py"
```

```text
{'step': 3, 'position': 192, 'ranks': 1, 'rank': 0}
resumed run == uninterrupted run: True
iter(start_step=3):              True
```

The state names the *next* step. Two things to know:

- Every iteration of a pipeline starts at its resume point (step 0, or what was loaded), not where the
  previous iteration of the same object stopped. A pipeline derived from it (any builder call) also
  starts at the resume point. Save `state_dict()` when you checkpoint, not when you iterate.
- `position` is a position in *this rank's* item stream. It equals `step * local_batch` unless
  unreadable items were skipped (below). `load_state_dict` uses it only when the state was saved under the
  same data-parallel layout (`ranks`, `rank`); under any other it resumes at the step, so the whole state
  can be saved and loaded on any number of GPUs.

### Any number of GPUs

`Plan(batch=)` is the *global* batch. `Plan(rank=(size, r))` makes this process rank `r` of `size`, and
it reads the contiguous slice `batch // size` of every global batch (`batch` must be divisible by
`size`). The concatenation of the ranks' slices is the same global batch whatever `size` is, so a run
can be stopped on 8 GPUs and continued on 2 (see the previous example), and an 8-GPU run and a 1-GPU
run of the same plan see the same samples in the same global order.

With a torch `DeviceMesh`, [`forebay.data_parallel`][forebay.data_parallel] returns `(size, rank)` along the
mesh dimensions that shard data. Ranks that differ only along tensor, pipeline or context dimensions get
the same data:

```python
--8<-- "snippets/model_data_parallel.py"
```

```text
rank 0: dp rank 0 of 2, local batch 32, first rows [243, 133, 160]
rank 1: dp rank 0 of 2, local batch 32, first rows [243, 133, 160]
rank 2: dp rank 1 of 2, local batch 32, first rows [222, 146, 253]
rank 3: dp rank 1 of 2, local batch 32, first rows [222, 146, 253]
```

(Four CPU processes with the `gloo` backend, a `2 x 2` mesh of `dp` and `tp`.) One process driving
several GPUs passes a list of devices to `.to_torch([...])`: device `i` is data-parallel rank
`rank * n + i`, and each batch is a list of per-device batches.

## Epochs

The plan is a stream of steps. What happens at an epoch's end, when the epoch's length is not a multiple
of the global batch, is the plan's `last` ([`forebay.Last`][forebay.options.Last]):

| `Plan(last=)` | the epoch's last step | every item once per epoch | every batch full |
|---|---|---|---|
| `forebay.Last.WRAP` (default) | carries on into the next epoch's first items; a step belongs to the epoch of its first item | yes | yes |
| `forebay.Last.DROP` | skipped: up to `batch - 1` items sit out the epoch (a different few each epoch when shuffled) | no | yes |
| `forebay.Last.PARTIAL` | holds only the epoch's remaining items, a smaller batch | yes | no |

`WRAP` suits training (no item is lost and no step is short). `PARTIAL` is exact evaluation: one pass is
every item exactly once. Each batch's `epoch` holds its items' epochs. On a data-parallel plan, a `PARTIAL`
step's items are the first of its global batch, so ranks get unequal shares of the last step, some possibly
none (an empty batch): sum the per-rank counts rather than averaging per-rank means. Bucketed batches
(`.image(buckets=)`, video and audio buckets, audio budgets) take only `WRAP`: a bucket's items wait for the
bucket to fill.

```python
--8<-- "snippets/model_epochs.py"
```

```text
len(pipe) = 3 ; epoch bounds: [(0, 3), (3, 6), (6, 8)]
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
| [`pipe.steps_per_epoch(e)`][forebay.Pipeline.steps_per_epoch], `len(pipe)` | the steps of epoch `e` (of epoch 0 for `len`) |
| [`pipe.epoch(e)`][forebay.Pipeline.epoch] | iterates exactly those steps, then stops |
| `for step, batch in pipe` | the continuous stream, forever |

`pipe.epoch(e)` yields the same batches the continuous stream has at those steps, so a loop over
`pipe.epoch(e)` and a resumed continuous loop agree. Epochs can differ in length once the sampling spec
makes them so (`RepeatFactor`, window plans: [Sampling and balance](sampling.md)); ask for each epoch's
bounds rather than assuming one length.

!!! warning "Budget batching"
    With [`forebay.Budget`][forebay.Budget] (batches sized by a budget, not a count) `epoch_bounds`,
    `steps_per_epoch` and `len(pipe)` count steps of the full `Plan.batch` size, not the variable batches,
    so they are far too small. Count steps with `plan_view` instead
    ([Sampling and balance](sampling.md#budget-batching)).

## What a batch contains

Iterating yields `(step, batch)`. `batch` is a dict with three kinds of entries:

1. **The lane's outputs**: the decoded data, e.g. `image` for the image lane.
2. **Dataset columns** you asked for: `label` always comes with image and video; others come with
   [`Pipeline.fields`][forebay.Pipeline.fields] (category codes as `int64`, numbers as `float32`; the
   names of the codes are in `pipe.attributes().names[...]`).
3. **Metadata** about where each item came from: `row` (the dataset row), `position` (in the item
   stream), `epoch` (each item's epoch), `failures` and `skipped` (below), and lane-specific keys such as `crop` (the crop box in
   source pixels), `start` (video), `unit`, `bucket`, `length` (audio).

```python
--8<-- "snippets/model_batch.py"
```

```text
crop      Tensor  torch.float32  (8, 4)
image     Tensor  torch.uint8    (8, 3, 16, 16)
label     Tensor  torch.int64    (8,)
position  list                   [0, 1, 2, 3, 4, 5, 6, 7]
row       list                   [34, 74, 152, 138, 19, 208, 172, 107]
failures  int                    0
skipped   int                    0
kind      Tensor  torch.int64    (8,)
quality   Tensor  torch.float32  (8,)
epoch     list                   [0, 0, 0, 0, 0, 0, 0, 0]
['cat', 'dog', 'fox', 'owl']
```

Data arrays are tensors of the output library on the device; the small per-sample metadata (`row`,
`position`, `epoch`) is host-side. Augmentation stages modify entries (`image` after `.augment`) or add them
(`.mixup` mixes `image` and adds soft targets in `target`, `.heatmaps` adds `heatmap`, `.text` can add tokens); the reference for each
method lists what it adds. `batch["row"]` is the key back to your own data: index a side table with it.

The keys of each lane:

| lane | entries |
|---|---|
| `.image` | `image`, `label`, `crop`, `row`, `position`, `failures`, `skipped`; `flip`, `unit` (image clips), `bucket`, `image_size` (short-edge crops) when the options call for them |
| `.video` | `video` (and `audio` with `.audio`), `label`, `row`, `position`, `start`, `frame`, `crop`, `unit`, `bucket`, `short`, `failures`, `skipped`, `replaced` |
| `.audio` (no video) | `audio`, `length`, `row`, `position`, `bucket`, `failures` |
| `.tensor` | one entry per named column, `row`, `position`, `failures` (`<name>_len` for ragged columns) |
| `.patches` | `image` (the patches), `label`, `row`, `position`, `class`, `centre`, `start`, `failures` |
| `.python` | whatever your function returns, collated; see [`Pipeline.python`][forebay.Pipeline.python] |

## Samples that cannot be read

A dataset of a million files has broken ones. forebay's default is to keep going and count:

- a sample whose bytes cannot be read or decoded is replaced by another sample of the same batch, and
  counted in `batch["failures"]`;
- an item the plan cannot read at all is skipped and the batch is filled from the items after it
  (counted in `batch["skipped"]`); this is the one case where `position` falls behind
  `step * local_batch`.

The batch size never changes. To stop a run that is eating bad data, put a limit on the output:
`max_failures` (total) or `max_failure_rate` (a share of delivered samples, checked once 1,000 have
been delivered) raise a `RuntimeError` once exceeded.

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

The limits are checked on the consumer's side as batches arrive, so the error surfaces in the training
loop. Three limits of this:

- **No limit is set by default**, so a dataset that is entirely broken trains on repeated
  copies of whatever little loaded, without an error, unless every read of a step fails (that raises).
  Set `max_failures` or `max_failure_rate` for real runs, and look at `pipe.explain()`, which reports
  the lanes' failure counters.
- A multi-lane batch (two image columns, several cameras) needs every item readable in every lane, since
  the lanes must agree on the items; there a skipped item is an error rather than a refill.
- [`forebay.OnError`][forebay.OnError] is the policy of [`Pipeline.python`][forebay.Pipeline.python] only:
  `RAISE` (default) raises your function's exception, `REPLACE` counts it as a failure and fills the
  slot like any other.

## Lanes, stages and outputs

A pipeline is built in three parts, normally in this order.

| part | what it does | methods |
|---|---|---|
| **lane** | reads and decodes the plan's items into the batch's arrays, on native threads | [`.image`][forebay.Pipeline.image], [`.video`][forebay.Pipeline.video], [`.audio`][forebay.Pipeline.audio], [`.patches`][forebay.Pipeline.patches], [`.tensor`][forebay.Pipeline.tensor], [`.python`][forebay.Pipeline.python] |
| **stages** | transform the whole batch, in the order you call them | [`.geometric`][forebay.Pipeline.geometric], [`.augment`][forebay.Pipeline.augment], [`.mosaic`][forebay.Pipeline.mosaic], [`.mixup`][forebay.Pipeline.mixup], [`.kernel`][forebay.Pipeline.kernel], [`.heatmaps`][forebay.Pipeline.heatmaps], [`.text`][forebay.Pipeline.text], [`.offsets`][forebay.Pipeline.offsets], [`.map`][forebay.Pipeline.map] |
| **output** | hands the batch to a library and sets the loader knobs | [`.to_torch`][forebay.Pipeline.to_torch], [`.to_jax`][forebay.Pipeline.to_jax], [`.to_dlpack`][forebay.Pipeline.to_dlpack], [`.to_numpy`][forebay.Pipeline.to_numpy] |

A *lane* is the part that touches the dataset: it receives the plan's rows and returns decoded arrays.
Calling `.image(column=...)` again adds a second image lane over the same plan (a frame pair), and
`.video(column=...)` more cameras; their batches are merged. A *stage* never touches storage: it takes
the batch dict and returns one, usually on the GPU and on the whole batch at once (a fused kernel per
augmentation, not a Python call per sample). `.map(fn)` is the escape hatch: your function gets the
batch dict. The *output* picks the array library; everything before it is the same for every output.

!!! note "One plan, one dataset"
    A pipeline's lanes share the plan: same items, same order. If your sample is a pair or a group of
    different tables, make it one dataset with several columns ([Getting data in](../guides/ingest.md)),
    not several pipelines kept in step by hand.

## Threads, lookahead and the hand-over

Nothing in forebay is a worker process. Native threads read and decode; the consumer is your training
loop.

- `threads` is the decode / worker thread count per lane (default: this machine's cores).
- `lookahead` is how many batches the planner runs ahead. Because the plan is a function, forebay knows
  step `s + 4` already and issues its reads early, merged by the read scheduler.
- `max_batches_out` is how many finished batches the lanes hold out at once: the size of the buffer
  pool. `io_limit` is the number of concurrent IO requests. `prefetch` is how many batches are gathered
  (and mapped) ahead on helper threads.
- Every one of these can be set on the output call, and a saved [`forebay.Tuning`](tuning.md) overrides them
  with values measured for the machine.

A batch is handed over without the CPU waiting for the GPU. Each batch has a *ready event* recorded on
the stream that produced it. When you read `batch["image"]`, forebay makes **your current CUDA stream
wait on that event** and returns the tensor zero-copy (DLPack): the loop below queues work behind the
batch without synchronising, and forebay recycles the buffer only after work queued on it so far is done.

```python
--8<-- "snippets/model_handover.py"
```

```text
checksum 993.812
{'steps': 8, 'samples': 512} True
```

Consequences:

- Use the tensors on the current stream, as in any torch code. If you move them to another stream, order
  it against the current one yourself (`stream.wait_stream(torch.cuda.current_stream())`).
- A batch's buffers go back to the lane's pool when its tensors are freed. Keeping batches alive (a list of
  tensors) ties them up, and forebay warns once the loop has held all of them for 30 s. `.clone()` what
  you keep, or raise `max_batches_out`.
- `to_dlpack` and raw pointers give you the stream protocol directly ([Where batches
  go](../getting-started/outputs.md)).
- If you take longer to consume than forebay to produce, the lanes block on a free buffer and idle;
  [`pipe.explain()`](explain.md) tells whether the loader or the loop was the bottleneck.
