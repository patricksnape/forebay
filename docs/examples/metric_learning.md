# Metric learning: P x K batches (MPerClassSampler)

## What the canonical loader does
`pytorch_metric_learning.samplers.MPerClassSampler(labels, m, batch_size)` (v3,
[source](https://github.com/KevinMusgrave/pytorch-metric-learning/blob/master/src/pytorch_metric_learning/samplers/m_per_class_sampler.py)).
Each batch holds `batch / m` classes taken from a class rotation (shuffled, reshuffled when exhausted, so every class appears equally often),
with `m` members each from a per-class rotation (each sample used about equally often, no repeats within a batch while a class has at least `m` rows).
An epoch is long enough to cover the largest class.

## The forebay pipeline
```python
--8<-- "zoo/metric_learning/forebay_loader.py"
```

- [`forebay.Balance("label")`][forebay.Balance] makes every class equally frequent.
- [`forebay.PerBatch("label", k=m)`][forebay.PerBatch] composes each batch of `batch / m` classes with `m` distinct rows each. A rule needs a window plan, so the plan carries a [`forebay.Window`][forebay.Window].
- `epoch_size` sets the epoch length (MPerClassSampler's rule: enough batches to cover the largest class).
- [`Pipeline.image`][forebay.Pipeline.image] decodes and crops on the GPU.

## Checked against the canonical loader
`python zoo/metric_learning/check.py <image lance with a label column>`; ImageNet val, `m = 4`, batch 64.

| | MPerClassSampler | forebay |
|---|---|---|
| batches exactly P x m | 100% | 99.6% |
| repeated rows within a batch | 0 | 48 of 52,032 uses (0.09%) |
| class frequency vs uniform (TV) | - | 0.023 (sampling noise 0.055) |
| lane rows == plan view | - | yes |

## Throughput
ImageNet-500, 64 classes x 4, batch 256. Measured on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads), data in the page cache, samples/s in steady state (median of alternating runs). "As-is" is forebay on the data as it is (indexed in place, default settings); "baked + tuned" is forebay on data prepared with [`bake_for`][forebay.bake_for] and settings from [`tune`][forebay.tune]. Method: [Performance](../performance/index.md).

| canonical (PML + ImageFolder, 12 workers) | as-is | baked + tuned |
|---|---|---|
| 1,567/s | 12,635/s (x8.1) | 19,623/s (x12.5) |

JPEG decode is the limit on this machine (threads-bound as-is, CPU-bound baked).

## Caveats
- forebay composes batches inside resident windows, the reference rotates endlessly with random access, so a few remainders at window boundaries are relaxed (the 0.4% of batches that are not exactly P x m, and the repeated rows above).
