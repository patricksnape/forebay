# Can you trust the order?

If your images are stored in class folders, reading nearby files together can put
many images of the same class in one batch. You can check for this before training
with [`plan.quality()`][forebay.Plan.quality]. It runs on the CPU and uses the index
without decoding the images.

## Compare two shuffles

Use the 256 images from [Read your first batch](../getting-started/first-pipeline.md).
Each of the four classes has 64 images. In a randomly shuffled batch of 32, you
would expect about eight images of each class. How much do those counts vary
from batch to batch?

```python
--8<-- "snippets/plan_quality.py"
```

Both plans use every image once per epoch. The difference shows up in the
`mixing` and `neighbors` lines.

| What the report measures | Global shuffle | `Runs(8)` |
|---|---|---|
| Variation in class counts relative to a random shuffle | 1.08× | 2.6× |
| How often neighbouring rows share a batch relative to a random shuffle | 1.25× | 7× |
| `quality.ok` | `True` | `False` |

`Runs(8)` keeps groups of eight neighbouring rows together. In this dataset,
neighbours usually belong to the same class. For these images, keep the global
shuffle. For a dataset already stored in random order, grouping neighbours can
save reads while preserving the mix of classes.

<details markdown="1">
<summary>Read the full reports for both shuffles</summary>

```text
plan quality: 2 epochs of 256 samples in batches of 32, shuffle=forebay.Shuffle.GLOBAL
  ok    coverage    every sample is used exactly once in each epoch
  ok    epochs      one epoch's order does not predict the next's (correlation +0.039)
  ok    order       the order does not follow the storage order (correlation +0.075)
  ok    mixing      batches mix the 4 label values as a true shuffle does (counts vary 1.08x)
  ok    neighbors   storage neighbours share a batch 1.25x as often as in a true shuffle
ok: True

plan quality: 2 epochs of 256 samples in batches of 32, shuffle=forebay.Runs(8)
  ok    coverage    every sample is used exactly once in each epoch
  ok    epochs      one epoch's order does not predict the next's (correlation -0.003)
  note  order       unclear whether the order follows the storage order (correlation -0.141; rows move in groups, about 115 an epoch, so chance gives up to 0.28)
  poor  mixing      counts per batch of the 4 label values vary 2.6x a true shuffle's
                    fix: forebay.Shuffle.GLOBAL, wider forebay.Blocks(b, w), or prime the dataset (a primed copy is stored in random order)
  note  neighbors   storage neighbours share a batch 7x as often as in a true shuffle: fine if neighbouring rows are unrelated
ok: False
```

</details>

## What each line means

The report compares your plan with a fresh random permutation each epoch.
Read `ok` as consistent with that comparison, `note` as a difference worth
checking and `poor` as a reason to investigate. `quality.ok` is false if any
measure is `poor`.

| Measure | Question | Expected for a random shuffle |
|---|---|---|
| `coverage` | Does each epoch use every sample as often as intended? | Once each, or according to the [weights](../concepts/sampling.md) |
| `ranks` | Do different ranks receive the same samples in a step? | No overlap for ordinary sampling |
| `epochs` | Does one epoch's order predict the next? | Correlation near zero |
| `order` | Does the order follow storage order? | Correlation near zero |
| `mixing` | How much do class counts vary between batches? | Close to 1× |
| `neighbors` | How often do rows stored together appear in the same batch? | Close to 1× |

The `ranks` line appears with more than one rank. The `mixing` check uses
the label column by default. To check a different attribute, use
`plan.quality(by="camera")`, for example. Without a label or a column you
choose, the report omits this check. [`pipe.check()`][forebay.Pipeline.check]
also checks mixing.

If your training plan needs a random order, add `assert quality.ok, str(quality)`
to your tests. In the example above, this check passes for the global shuffle
and fails for `Runs(8)`. For evaluation, you may want to keep the samples in
storage order with `Shuffle.NONE`. In that case, a poor score for order is expected.

## When the order is poor

1. Compare with `forebay.Shuffle.GLOBAL` to see whether the storage layout
   explains the result.
2. If you need to read nearby samples together, try a wider shuffle window
   with [`forebay.Blocks`][forebay.Blocks] or increase the [window pool](../concepts/shuffle.md#window-plans).
3. If neighbouring rows are consistently alike, consider a [primed copy](../concepts/priming.md)
   in shuffled order. Check the mix again before training.

Use [`pipe.tradeoffs()`][forebay.Pipeline.tradeoffs] to compare the request counts
and label diversity of the alternatives. [Querying the plan](plan-view.md)
shows how to inspect individual batches.

## Check it yourself

You can also calculate the statistics from the rows in `plan.view()`. This
example creates a table of 20,000 labels in `data/order`, sorts them by class
and compares 20 epochs with permutations from NumPy.

```python
--8<-- "snippets/plan_quality_by_hand.py"
```

```text
each row once per epoch: True
         |corr. with storage|  neighbours in a batch  std of class counts
forebay                0.0064                  252.7                 4.74
numpy                  0.0041                  258.5                 4.77
```

The last column shows the standard deviation of the class counts. Both runs
give about 4.7 images. The two orders differ, but their batches have a similar
mix of classes.

## A report to share

Run `forebay report data/ds` for an HTML report on the default image plan.
For your own pipeline, [`forebay.quality.compare`][forebay.quality.compare]
compares the plans' sampling, throughput and requests in one file.

```python
forebay.quality.compare(pipe, epochs=3, html_path="plan_report.html")
```
