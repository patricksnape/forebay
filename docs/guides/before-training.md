# Before you train

A forebay plan is a function of its arguments and the step, and every random draw comes from the seed and the
sample ([The model](../concepts/model.md#the-plan-is-a-function)). So the whole run is known before it starts:
which rows each step reads, how each sample will be cropped and augmented, and what the pipeline will hold. You can
ask about any of it, at any step, before the first one runs. None of these calls trains or reads more than the
manifest and media indexes, except `item_at` and `batch_at`, which make the one batch you ask for.

| question | call | what it reads |
|---|---|---|
| Can the data meet the plan? | [`Pipeline.check`][forebay.Pipeline.check] | the manifest |
| What will each step read: labels, repeats, requests, bytes? | [`Plan.view`][forebay.Plan.view] | the manifest (video: and the media indexes) |
| What would another shuffle or window cost? | [`Pipeline.tradeoffs`][forebay.Pipeline.tradeoffs] | the manifest |
| How much host, pinned and GPU memory will it hold, and is that more than the machine has? | [`Pipeline.resources`][forebay.Pipeline.resources] | the manifest |
| Where will a given row be delivered? | [`Pipeline.positions_of`][forebay.Pipeline.positions_of] | nothing |
| What will that sample look like there? | [`Pipeline.item_at`][forebay.Pipeline.item_at] | its batch |
| What exactly was the batch at step `s`? | [`Pipeline.batch_at`][forebay.Pipeline.batch_at] | that batch |

One plan and its pipeline, all of them:

```python
--8<-- "snippets/before_training.py"
```

```text
check: no problems found
[{'label': 0, 'n': 128}, {'label': 1, 'n': 128}, {'label': 2, 'n': 128}, {'label': 3, 'n': 128}]
host 134 MB, gpu 25 MB
position 22911 step 357 row 5 (3, 64, 64)
step 1234 rows [42, 116, 56, 147] same pixels again: True
```

This is the toy data on a workstation with an RTX 2060 SUPER.

## What this is for

- **Check an augmentation policy on the examples you care about.** Pick the rows (a rare class, a hard case, an
  annotation you doubt), find their positions, and look at each sample as training will see it, in the first
  epoch or the last.
- **Debug a loss spike.** A log that records the step is enough to rebuild that batch exactly, rows and pixels,
  on any machine, without replaying the run up to it.
- **Size a container before the job queues.** `resources()` says which allocation takes the memory and which
  setting shrinks it, against what the machine has free.
- **Compare sampling plans by their numbers.** `plan.view` and `tradeoffs` show class balance, repeats, requests
  per sample and their cost for each candidate, before any of them reads a byte.
- **Decide what repeats look like.** `Plan(draws=)` chooses whether a row's repeats are augmented afresh,
  exact within an epoch, or exact in every epoch ([Which uses look the same](../concepts/randomness.md#which-uses-look-the-same)).

## From a loss spike back to its samples

A training log that records each step's loss is enough to go back to the samples behind a spike, on any machine,
without replaying the run. The example stands a batch's brightness in for its loss:

```python
--8<-- "snippets/debug_spike.py"
```

```text
step 9 loss 130.2 rebuilt: 130.2
brightest sample: row 251 ['owl', '059.jpg'] flipped: False
planned rows match: True bytes read: 382930
```

1. `batch_at(step)` rebuilds the batch exactly as training received it: the same rows, and the same crops, flips
   and augmentation draws, since each comes from the seed and the sample. Feed it to the checkpoint saved just
   before the spike to reproduce the loss.
2. `batch["row"]` names each sample's dataset row, and `forebay.row_keys` maps a row to the file or URL it was
   indexed from. The batch also carries each sample's draws (`crop`, `flip`), so a bad crop shows as one.
3. `plan.view(steps=1, start=step)` shows what the plan read for that step, from the manifest alone: its rows, and
   their bytes and requests. A spike from a slow or failing read shows in `batch["failures"]` and `explain()`.

The toy data has no real losses; in a run, log the step next to the loss and keep the seed and the pipeline's
arguments with the checkpoint.

## Positions and steps

Two indices address what training receives. A sample's **position** is its absolute index in the plan's stream
of samples, all ranks together: `batch["position"]`, and what `state_dict()` saves. A batch's **step** is its
index. In a plain plan, while no read has failed, a position's step is `position // plan.global_batch_size`; duration buckets
and budgets regroup positions, and failed reads move them on. `positions_of(row, epochs=)` returns positions, `item_at(position)` takes one, and
`batch_at(step)` takes a step. With several ranks, `batch_at` gives this rank's part of the batch, and `item_at`
names the rank that delivers a position another rank holds.

`positions_of` computes a row's positions by inverting the plan's shuffle and weights, so finding a row in epoch
89 does not walk the 89 epochs before it. Window plans, duration buckets and budgets make their batches their own
way, regrouping positions into steps of their own; for those it walks the plan, and `item_at` finds a position's
step there too. `item_at` returns the sample whose position you asked for, or raises an error saying why its
batch does not hold it.

## What can differ

A sample is the same wherever you ask for it, with three exceptions:

- **A failed read.** A run replaces an unreadable sample with the next one (`batch["skipped"]` counts them),
  which moves every later sample one position on. A step alone is exact while no read failed before it. To
  rebuild what the run delivered after failures exactly, start from a state it saved before:
  `batch_at(step, start_position=)` with the cursor saved before that step (`state_dict()["position"]`), and
  `item_at(position, start_step=, start_position=)` with a saved state's step and cursor, from which the batches
  are made in turn until one holds the position.
- **CPU and GPU decoding.** Pixels can differ slightly between them, so ask the pipeline that trains, with its
  output call.
- **User randomness.** A `.map` or `forebay.Python` function that draws its own random numbers is outside the rule unless
  it draws them from the batch's `draw` keys.

`item_at` and `batch_at` start the sources for one batch, which costs a start-up. To look at many consecutive
steps, iterate `Pipeline.steps(start_step=)`.
