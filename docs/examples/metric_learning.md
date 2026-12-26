# Build batches for metric learning { #metric-learning-p-x-k-batches-mperclasssampler }

Metric learning teaches a model to put images of the same class close together. The loss
compares images within a batch, so each batch needs several classes and several images of
each. This is often called *P x K* sampling. This example builds such batches as
`MPerClassSampler` does.

## What the original loader does { #what-the-canonical-loader-does }

The original is `MPerClassSampler(labels, m, batch_size)` from pytorch-metric-learning v3
([source](https://github.com/KevinMusgrave/pytorch-metric-learning/blob/0e0a963a047c4c3e92c262d49f6ae41553338f8b/src/pytorch_metric_learning/samplers/m_per_class_sampler.py)).

- **Classes.** Each batch takes the next `batch / m` classes from a shuffled list. When
  the list runs out, it is shuffled again. Every class appears equally often.
- **Images.** Each class gives `m` images from a shuffled list of its own. The images of a
  class are used about equally often, and a batch has no repeats if the class has at least
  `m` images.
- **Epochs.** An epoch is long enough to cover the largest class.

## The Forebay pipeline

```python
--8<-- "zoo/metric_learning/forebay_loader.py"
```

Four arguments of the plan replace the sampler.

| Argument | What it does |
|---|---|
| [`weights=forebay.Balance("label")`][forebay.Balance] | Makes every class equally frequent. |
| [`batching=forebay.PerBatch("label", k=m)`][forebay.PerBatch] | Fills each batch with `batch / m` classes and `m` different images of each. |
| [`shuffle=forebay.StorageWindow(...)`][forebay.StorageWindow] | Keeps a pool of images in memory to build the batches from. A rule needs one. |
| `epoch_size=epoch_batches * batch` | Sets the length of an epoch. Pass enough batches to cover the largest class, as `MPerClassSampler` does. |

[`forebay.Image`][forebay.Image] then decodes the images, crops them at random and flips
them.

## Checked against the original loader { #checked-against-the-canonical-loader }

`python zoo/metric_learning/check.py IMAGE_LANCE` runs the check on a Lance dataset of
images with a `label` column. These results are for the ImageNet validation set with
`m = 4` and batches of 64.

| | MPerClassSampler | Forebay |
|---|---|---|
| batches exactly P x m | 100% | 99.6% |
| repeated rows within a batch | 0 | 48 of 52,032 uses (0.09%) |
| class frequency vs uniform (TV) | - | 0.023 (sampling noise 0.055) |
| delivered rows == plan view | - | yes |

TV is the total variation distance between two distributions. Random sampling alone would
give about 0.055 here, so 0.023 is no sign of an imbalance.

## Throughput

The workload is 500 ImageNet classes, in batches of 256 with 64 classes and 4 images of each.
See [Performance](../performance/index.md#method) for the timing and memory measurements.

<!-- zoo:rates -->

=== "A100"

    A100 40 GB with 16 CPU cores. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (21 workers) | 3,388/s | 0.41× | 12.74 GiB | 0.30 GiB | 2.35 s |
    | Optimised PyTorch (16 workers) | 8,308/s | 1.00× | 3.08 GiB | 0.33 GiB | 1.11 s |
    | Forebay default | 26,856/s | 3.23× | 1.60 GiB | 0.66 GiB | 0.52 s |
    | Forebay primed | 28,919/s | 3.48× | 1.42 GiB | 0.38 GiB | 0.29 s |

=== "Local Ryzen"

    Ryzen 5 3600 with an RTX 2060 SUPER. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (12 workers) | 1,766/s | 0.31× | 4.58 GiB | 0.29 GiB | 2.63 s |
    | Optimised PyTorch (12 workers) | 5,741/s | 1.00× | 1.48 GiB | 0.33 GiB | 1.37 s |
    | Forebay default | 17,755/s | 3.09× | 1.59 GiB | 0.69 GiB | 0.87 s |
    | Forebay primed | 19,299/s | 3.36× | 1.42 GiB | 0.41 GiB | 0.83 s |

<!-- /zoo:rates -->

## Caveats

A few batches are not exactly P x K. Forebay builds batches from the images in the current
window, while `MPerClassSampler` can reach any image at any time. Where a window ends,
Forebay relaxes the rule for the images that are left. This accounts for the 0.4% of
batches and the repeated images in the table.

## Upstream
[KevinMusgrave/pytorch-metric-learning](https://github.com/KevinMusgrave/pytorch-metric-learning/tree/0e0a963a047c4c3e92c262d49f6ae41553338f8b) at commit `0e0a963a047c4c3e92c262d49f6ae41553338f8b` (3.0.4, installed; 3.0.6 is current).

- The "upstream default" row runs its sampler, imported.
- Upstream's own machine settings: none (the project leaves the dataset and `DataLoader` to the user). The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| sampler | [`src/pytorch_metric_learning/samplers/m_per_class_sampler.py`, line 10](https://github.com/KevinMusgrave/pytorch-metric-learning/blob/0e0a963a047c4c3e92c262d49f6ae41553338f8b/src/pytorch_metric_learning/samplers/m_per_class_sampler.py#L10-L67) |

Where our loader differs from upstream's:

- the images are torchvision's `ImageFolder` with RandomResizedCrop(224), a flip, ToTensor and Normalize, our choice of the usual ImageNet input
