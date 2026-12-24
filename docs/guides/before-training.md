# Before you train

You can check the data, estimate how much memory a pipeline needs and preview a batch
before you build a model. If a training run later produces an unexpected loss, you can
also [rebuild the batch from the step number](#from-a-loss-spike-back-to-its-samples).

## Choose a check { #what-this-is-for }

| What do you want to know? | Where to start |
|---|---|
| Can the pipeline read the columns and make the batches I asked for? | [`pipe.check()`](#check-the-pipeline) |
| How much memory should I allow? | [`pipe.resources()`](#estimate-memory-use) |
| Does each batch contain a good mix of labels? | [`plan.quality()`](plan-quality.md) |
| Which files will I read, and how often? | [`plan.view()`](plan-view.md) |
| Would another shuffle save reads? | [`pipe.tradeoffs()`](../concepts/shuffle.md) |
| How will this image look in a particular epoch? | [`pipe.positions_of()` and `pipe.item_at()`](#positions-and-steps) |
| What did the model see at a particular step? | [`pipe.batch_at()`](#preview-a-batch) |

## Check the pipeline

Use the `data/ds` index from [Read your first batch](../getting-started/first-pipeline.md).
The following examples run in one Python session with PyTorch on a GPU or CPU.

```python
--8<-- "snippets/before_training.py:check"
```

```text
check: no problems found
```

[`check()`][forebay.Pipeline.check] inspects the plan and dataset metadata. Pass
`raise_on=None` to read all the findings together. A clean report means the checks
passed. An individual JPEG could still fail to decode when you read it.

## Estimate memory use

[`resources()`][forebay.Pipeline.resources] estimates how much memory the pipeline
will allocate. On a Ryzen 5 3600 with an RTX 2060 SUPER, the example reported the
following totals.

```python
--8<-- "snippets/before_training.py:memory"
```

```text
host memory (MB): 134
GPU memory (MB): 23
```

On a CPU, the example prints only the host estimate. Leave room for the model,
optimiser and any batches your loop keeps. If the total is too high, inspect the
[individual allocations](../concepts/memory.md#before-training-what-a-pipeline-will-hold)
to see which settings affect them.

## Positions and steps

Suppose you want to check the crop of image 5 in the last epoch of a 90-epoch run.
You know its **row** in the dataset. Find its **position** in the stream of samples,
then ask for the image at that position. Epochs start at zero, so the last one is 89.

```python
--8<-- "snippets/before_training.py:item"
```

```text
position 22911 step 357 row 5
image shape: (3, 64, 64)
```

The same row can appear at many positions, each with its own [random draws](../concepts/randomness.md).
[`positions_of`][forebay.Pipeline.positions_of] returns a list. Here the row appears once
in epoch 89, so the example uses the first result.

A **step** identifies a batch. With 64 images per step, position 22911 falls in step
`22911 // 64 = 357`. Use `item["step"]` when a plan groups samples into duration buckets
or batches by budget. For these plans and window plans, finding a position can require
walking the plan.

## Preview a batch

If you already know the step, use [`batch_at`][forebay.Pipeline.batch_at]. It reads one
batch and leaves your training loop at its current position.

```python
--8<-- "snippets/before_training.py:batch"
```

```text
first four rows: [42, 116, 56, 147]
same pixels again: True
```

Each call starts the sources again. For several consecutive batches, iterate
`pipe.steps(start_step=1234)`. In a [distributed run](multi-gpu.md), `batch_at` returns
the current rank's share. [`item_at`][forebay.Pipeline.item_at] raises an error if the
position belongs to another rank.

## From a loss spike back to its samples

Log the step number alongside each loss. Keep the dataset version, seed and pipeline settings
with the checkpoint. That gives you a way to inspect a surprising batch later.

Try it with NumPy on the CPU. This example logs the mean brightness of each batch in place
of a loss and finds the brightest of the first twelve batches.

```python
--8<-- "snippets/debug_spike.py:log"
```

Rebuild that batch and compare its brightness with the value in the log.

```python
--8<-- "snippets/debug_spike.py:replay"
```

```text
step 9 brightness 130.2 rebuilt: 130.2
```

Which file contributed the brightest image? Find its slot in the batch, look up the
corresponding dataset row and use [`forebay.row_keys`][forebay.row_keys] to recover the path.

```python
--8<-- "snippets/debug_spike.py:file"
```

```text
brightest sample: row 251 ['owl', '059.jpg'] flipped: False
```

The image came from `owl/059.jpg`. You can inspect `again["crop"][brightest]` to
see which region the model saw. To check the rows against the plan, request a
[view of that one step](plan-view.md).

```python
--8<-- "snippets/debug_spike.py:verify"
```

```text
planned rows match: True planned bytes: 382930
```

The byte count comes from the plan. For actual read failures, check the
[batch's failure counters](../concepts/model.md#samples-that-cannot-be-read).

## What can differ

- **Decoding.** CPU and GPU decoders can produce slightly different pixels. Rebuild
  the batch with the same pipeline and device settings you used for training.
- **Unreadable samples.** If the loader substituted another image, `item_at` raises
  an error for the original position.
- **Custom transforms.** For reproducible randomness in `.map` or `forebay.Python`,
  use the sample's [draw key](../concepts/randomness.md).

Reproducing a loss also requires the model state and any randomness used by the
training step. The batch alone lets you investigate the inputs.
