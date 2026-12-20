# Metric learning: P x K batches (pytorch-metric-learning MPerClassSampler)

Canonical: `pytorch_metric_learning.samplers.MPerClassSampler(labels, m, batch_size)` (v3).
Each batch is `batch / m` classes taken from a class rotation (shuffled, reshuffled when
exhausted: every class equally often), with `m` members each from a per-class rotation (each
sample used about equally, no repeats within a batch while a class has >= m rows). An epoch is
long enough to cover the largest class. [Source](https://github.com/KevinMusgrave/pytorch-metric-learning/blob/master/src/pytorch_metric_learning/samplers/m_per_class_sampler.py)

forebay: `Plan(weights=Balance("label"), rule=PerBatch("label", k=m), epoch_size=..., window=StorageWindow(...))`.

Check (`python zoo/metric_learning/check.py <image lance with label>`; ImageNet val, m 4, batch 64):
| | reference | forebay |
|---|---|---|
| batches exactly P x m | 100% | 99.6% |
| repeated rows within a batch | 0 | 48 of 52,032 uses (0.09%) |
| class frequency vs uniform (TV) | - | 0.023 (sampling noise 0.055) |
| engine rows == plan.view() | - | yes |

Gaps found and fixed in forebay (window composer, forebay-plan `window.rs`):
- PerBatch / Homogeneous took the first k pending uses of a group, so two uses of one read
  (oversampling) landed in the same batch: 1,319 repeated rows. Now k *distinct* rows.
- Remainders at window boundaries were topped up with repeats of themselves (1,888 filled uses,
  each a repeat). Now completed from fresh uses of the group, then from other rows of the group
  placed in this or the previous window (still resident); a short last chunk is completed with
  whole donor groups; second copies wait for a later round. Batches P x m: 98.3% -> 99.6%.
Residual difference: the reference rotates endlessly with random access; forebay composes within
resident windows, so a few remainders at window boundaries are relaxed.
