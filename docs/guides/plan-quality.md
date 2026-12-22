# Can you trust the order?

A model trains well when every sample is used, each epoch comes in a new order, and each batch looks like the whole
dataset. [`plan.quality()`][forebay.Plan.quality] measures these properties for the plan you are about to train with. It reads no data and
needs no GPU: the plan already fixes which samples each batch gets.

```python
--8<-- "snippets/plan_quality.py"
```

```text
plan quality: 2 epochs of 256 samples in batches of 32, shuffle=forebay.Shuffle.GLOBAL
  ok    coverage    every sample is used exactly once in each epoch
  ok    epochs      one epoch's order does not predict the next's (correlation +0.039)
  ok    order       the order does not follow the storage order (correlation +0.075)
  ok    mixing      batches mix the 4 label values as a true shuffle does (counts vary 1.08x)
  ok    neighbours  storage neighbours share a batch 1.25x as often as in a true shuffle
ok: True

plan quality: 2 epochs of 256 samples in batches of 32, shuffle=forebay.Runs(8)
  ok    coverage    every sample is used exactly once in each epoch
  ok    epochs      one epoch's order does not predict the next's (correlation -0.003)
  note  order       unclear whether the order follows the storage order (correlation -0.141; rows move in groups, about 115 an epoch, so chance gives up to 0.28)
  poor  mixing      counts per batch of the 4 label values vary 2.6x a true shuffle's
                    fix: forebay.Shuffle.GLOBAL, wider forebay.Blocks(b, w), or prime the dataset (a primed copy is stored in random order)
  note  neighbours  storage neighbours share a batch 7x as often as in a true shuffle: fine if neighbouring rows are unrelated
ok: False
```

The toy images are stored by class. The default order mixes them, while `Runs(8)` puts eight stored neighbours
in each batch together, so its batches hold too many images of some classes and too few of others.

Use it in a training script or a test, where `quality.ok` is False when any property is poor:

```python
quality = plan.quality()
assert quality.ok, quality.text()
```

## What each line means

| line | question | a true shuffle |
|---|---|---|
| `coverage` | Does each epoch use every sample as often as the plan says? | once each, or by its [weight](../concepts/sampling.md) |
| `ranks` | Do the GPUs of a data-parallel job get different samples? Shown with `Plan(world_size=)` above 1. | no sample shared |
| `epochs` | Does each epoch have a new order? | correlation near 0 |
| `order` | Does the order follow the storage order? | correlation near 0 |
| `mixing` | How much do the counts of each class vary from batch to batch? | 1.00x |
| `neighbours` | How often do rows stored next to each other share a batch? | 1.00x |

A true shuffle is a new, uniformly random order each epoch, as `torch.randperm` gives. Each line ends in one of three
verdicts:

- **ok**: as good as a true shuffle.
- **poor**: worse than chance explains, with what to change.
- **note**: different from a true shuffle, for a reason to judge yourself. Stored neighbours that share a batch do no harm
  when they are unrelated, as in a [primed copy](../concepts/priming.md), which is stored in random order. They do harm when they are
  frames of one video.

`mixing` uses the label. Name another column when something else should mix, such as the camera, the site or the
source of a sample: `plan.quality(by="camera")`. Without a label or `by=`, that line is left out.

An evaluation plan in storage order (`Shuffle.NONE`) is reported as poor. That is the order an evaluation wants.

[`pipe.check()`][forebay.Pipeline.check] includes the `mixing` measure, so a plan that mixes badly is reported with the pipeline's other problems.

## Check it yourself

`plan.view()` lists every sample of any steps, so nothing here has to be taken on trust. This script compares
20 epochs of the default order with NumPy's permutations, using NumPy alone for the measurements:

```python
--8<-- "snippets/plan_quality_by_hand.py"
```

```text
each row once per epoch: True
         |corr. with storage|  neighbours in a batch  std of class counts
forebay                0.0064                  252.7                 4.74
numpy                  0.0041                  258.5                 4.77
```

The two agree on all three measures. The batches a loop receives are the ones the plan lists: `batch["row"]` holds the
rows, so a training log can confirm it.

## A report to share

`forebay.tools.plan_report` writes one HTML page with the quality of your plan and charts that compare it with other
ways to read the same data: their speed, their requests and the classes in each batch.

```python
from forebay.tools.plan_report import compare

compare(pipe, epochs=3, html_path="plan_report.html")
```

`python -m forebay.tools.plan_report data/ds` does the same for an image dataset with the default plan.

## When the order is poor

- **Use the default**, `forebay.Shuffle.GLOBAL`, when the data is on a local disk. It costs little there.
- **On object storage**, where a global shuffle needs one request per sample, widen
  [`Blocks(b, w)`][forebay.Blocks] or the [window's pool](../concepts/shuffle.md#window-plans) until `mixing` is close to 1.
- **[Prime](../concepts/priming.md) the dataset** to store it in random order. Runs and blocks then mix as well as a shuffle.

[Shuffling and IO cost](../concepts/shuffle.md) explains the choices, and
[`pipe.tradeoffs()`][forebay.Pipeline.tradeoffs] compares what each reads and how well it mixes.
