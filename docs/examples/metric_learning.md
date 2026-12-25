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

The workload is 500 ImageNet classes, in batches of 256 with 64 classes and 4 images of
each. Rates are samples per second in steady state, each the median of alternating runs.
The machine had an A100-SXM4-80GB, 16 CPU cores and 64 GiB of RAM (Modal), and the data
was in the page cache. "As-is" reads the source files in place with the default settings.
"Primed" reads a copy of the data prepared with [`prime_for`][forebay.priming.prime_for].
"Tuned" uses the settings that [`tune`][forebay.tune] measured on this machine.
[Performance](../performance/index.md) describes the method.

| loader | rate | vs original | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| PML + ImageFolder (workers 12) | 2,615/s |  | 5.8 GB | 0.3 GB | 1.97 s |
| Forebay as-is (JPEG folder) | 28,986/s | x11.1 | 1.6 GB | 0.7 GB | 1.51 s |
| Forebay primed + tuned | 33,014/s | x12.6 | 1.5 GB | 0.4 GB | 0.53 s |

Decoding JPEG on the CPU is the limit. The loader uses all 16 cores, both as-is and with
the primed copy, and the GPU is about half busy.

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
