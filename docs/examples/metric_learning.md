# Metric learning: P x K batches (MPerClassSampler)

## What the canonical loader does
The canonical loader is `pytorch_metric_learning.samplers.MPerClassSampler(labels, m, batch_size)` (v3,
[source](https://github.com/KevinMusgrave/pytorch-metric-learning/blob/master/src/pytorch_metric_learning/samplers/m_per_class_sampler.py)).
Each batch holds `batch / m` classes, taken from a class rotation that is shuffled and reshuffled when exhausted, so every class appears equally often.
Each class contributes `m` members, taken from a per-class rotation. Each sample is used about equally often, and a batch has no repeats while a class has at least `m` rows.
An epoch is long enough to cover the largest class.

## The forebay pipeline
```python
--8<-- "zoo/metric_learning/forebay_loader.py"
```

- [`forebay.Balance`][forebay.Balance] makes every class equally frequent.
- [`forebay.PerBatch`][forebay.PerBatch] composes each batch of `batch / m` classes with `m` distinct rows each. A rule like this needs a window plan, so the plan carries a [`forebay.Window`][forebay.Window].
- The plan's epoch size follows MPerClassSampler's rule: enough batches to cover the largest class.
- [`Pipeline.image`][forebay.Pipeline.image] decodes and crops on the GPU.

## Checked against the canonical loader
`python zoo/metric_learning/check.py <image lance with a label column>` runs the check. Here it ran on ImageNet val with `m = 4` at batch 64.

| | MPerClassSampler | forebay |
|---|---|---|
| batches exactly P x m | 100% | 99.6% |
| repeated rows within a batch | 0 | 48 of 52,032 uses (0.09%) |
| class frequency vs uniform (TV) | - | 0.023 (sampling noise 0.055) |
| lane rows == plan view | - | yes |

## Throughput
The workload is ImageNet-500 with 64 classes x 4 at batch 256. Figures are samples/s in steady state, the median of alternating runs, on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads) and the data in the page cache. "As-is" is forebay on the data as it is, indexed in place with default settings. "Primed + tuned" is forebay on data prepared with [`prime_for`][forebay.prime_for], with settings from [`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

| canonical (PML + ImageFolder, 12 workers) | as-is | primed + tuned |
|---|---|---|
| 1,567/s | 12,635/s (x8.1) | 19,623/s (x12.5) |

JPEG decode is the limit on this machine. As-is the loader is bound by its threads, and primed it is CPU-bound.

## Caveats
- forebay composes batches inside resident windows, while the reference rotates endlessly with random access. A few remainders at window boundaries are therefore relaxed. They account for the 0.4% of batches that are not exactly P x m, and for the repeated rows above.
