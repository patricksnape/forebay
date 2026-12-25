# Metric learning: P x K batches (pytorch-metric-learning MPerClassSampler)

## Original loader

`pytorch_metric_learning.samplers.MPerClassSampler(labels, m, batch_size)` (v3).
Each batch is `batch / m` classes taken from a class rotation (shuffled, reshuffled when
exhausted: every class equally often), with `m` members each from a per-class rotation (each
sample used about equally, no repeats within a batch while a class has >= m rows). An epoch is
long enough to cover the largest class. [Source](https://github.com/KevinMusgrave/pytorch-metric-learning/blob/0e0a963a047c4c3e92c262d49f6ae41553338f8b/src/pytorch_metric_learning/samplers/m_per_class_sampler.py)

## Forebay pipeline

`Plan(weights=Balance("label"), batching=PerBatch("label", k=m), epoch_size=..., shuffle=StorageWindow(...))`.

## Check

`python zoo/metric_learning/check.py <image lance with label>`; ImageNet val, m 4, batch 64:

| | reference | Forebay |
|---|---|---|
| batches exactly P x m | 100% | 99.6% |
| repeated rows within a batch | 0 | 48 of 52,032 uses (0.09%) |
| class frequency vs uniform (TV) | - | 0.023 (sampling noise 0.055) |
| engine rows == plan.view() | - | yes |

## Throughput

`python zoo/metric_learning/bench.py IMAGE_FOLDER INDEX_DIR BAKE_DIR` compares the loaders.
[Performance](../../docs/performance/index.md) has the results.

## Differences

- The reference rotates endlessly with random access. Forebay composes batches within resident windows, so a few
  remainders at window boundaries are relaxed: 0.4% of batches are not exactly P x m, and 0.09% of uses repeat a row.

## Upstream
[KevinMusgrave/pytorch-metric-learning](https://github.com/KevinMusgrave/pytorch-metric-learning/tree/0e0a963a047c4c3e92c262d49f6ae41553338f8b) at commit `0e0a963a047c4c3e92c262d49f6ae41553338f8b` (3.0.4, installed; 3.0.6 is current).

- The "upstream default" row runs its sampler, imported.
- Upstream's own machine settings: none (the project leaves the dataset and `DataLoader` to the user). The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| sampler | [`src/pytorch_metric_learning/samplers/m_per_class_sampler.py`, line 10](https://github.com/KevinMusgrave/pytorch-metric-learning/blob/0e0a963a047c4c3e92c262d49f6ae41553338f8b/src/pytorch_metric_learning/samplers/m_per_class_sampler.py#L10-L67) |

Where our loader differs from upstream's:

- the images are torchvision's `ImageFolder` with RandomResizedCrop(224), a flip, ToTensor and Normalize, our choice of the usual ImageNet input
