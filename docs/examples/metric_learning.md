# Metric learning: P x K batches (MPerClassSampler)

## What the canonical loader does
The canonical loader is `pytorch_metric_learning.samplers.MPerClassSampler(labels, m, batch_size)` (v3,
[source](https://github.com/KevinMusgrave/pytorch-metric-learning/blob/0e0a963a047c4c3e92c262d49f6ae41553338f8b/src/pytorch_metric_learning/samplers/m_per_class_sampler.py)).
Each batch holds `batch / m` classes, taken from a class rotation that is shuffled and reshuffled when exhausted, so every class appears equally often.
Each class contributes `m` members, taken from a per-class rotation. Each sample is used about equally often, and a batch has no repeats while a class has at least `m` rows.
An epoch is long enough to cover the largest class.

## The forebay pipeline
```python
--8<-- "zoo/metric_learning/forebay_loader.py"
```

- [`forebay.Balance`][forebay.Balance] makes every class equally frequent.
- [`forebay.PerBatch`][forebay.PerBatch] composes each batch of `batch / m` classes with `m` distinct rows each. A rule like this needs a window plan, so the plan carries a [`forebay.StorageWindow`][forebay.StorageWindow].
- The plan's epoch size follows MPerClassSampler's rule: enough batches to cover the largest class.
- [`forebay.Image`][forebay.Image] decodes and crops on the GPU.

## Checked against the canonical loader
`python zoo/metric_learning/check.py <image lance with a label column>` runs the check. Here it ran on ImageNet val with `m = 4` at batch 64.

| | MPerClassSampler | forebay |
|---|---|---|
| batches exactly P x m | 100% | 99.6% |
| repeated rows within a batch | 0 | 48 of 52,032 uses (0.09%) |
| class frequency vs uniform (TV) | - | 0.023 (sampling noise 0.055) |
| delivered rows == plan view | - | yes |

## Throughput
The workload is ImageNet-500 with 64 classes x 4 at batch 256. Figures are samples/s in steady state, the median of alternating runs, on an A100-SXM4-80GB with 16 CPU cores and 64 GiB of RAM (Modal) and the data in the page cache. "As-is" is forebay on the data as it is, indexed in place with default settings. "Primed + tuned" is forebay on data prepared with [`prime_for`][forebay.priming.prime_for], with settings from [`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

| loader | rate | vs canonical | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| PML + ImageFolder (workers 12) | 2,615/s |  | 5.8 GB | 0.3 GB | 1.97 s |
| forebay as-is (JPEG folder) | 28,986/s | x11.1 | 1.6 GB | 0.7 GB | 1.51 s |
| forebay primed + tuned | 33,014/s | x12.6 | 1.5 GB | 0.4 GB | 0.53 s |

JPEG decode on the CPU is the limit: as-is and primed, the loader uses all 16 cores, with the GPU about half busy.

## Caveats
- forebay composes batches inside resident windows, while the reference rotates endlessly with random access. A few remainders at window boundaries are therefore relaxed. They account for the 0.4% of batches that are not exactly P x m, and for the repeated rows above.

## Upstream
[KevinMusgrave/pytorch-metric-learning](https://github.com/KevinMusgrave/pytorch-metric-learning/tree/0e0a963a047c4c3e92c262d49f6ae41553338f8b) at commit `0e0a963a047c4c3e92c262d49f6ae41553338f8b` (3.0.4, installed; 3.0.6 is current).

- The "upstream default" row runs its sampler, imported.
- Upstream's own machine settings: none (the project leaves the dataset and `DataLoader` to the user). The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| sampler | [`src/pytorch_metric_learning/samplers/m_per_class_sampler.py`, line 10](https://github.com/KevinMusgrave/pytorch-metric-learning/blob/0e0a963a047c4c3e92c262d49f6ae41553338f8b/src/pytorch_metric_learning/samplers/m_per_class_sampler.py#L10-L67) |

Where our loader differs from upstream's:

- the images are torchvision's `ImageFolder` with RandomResizedCrop(224), a flip, ToTensor and Normalize, our choice of the usual ImageNet input
