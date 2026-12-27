<div align="center">

<img src="https://raw.githubusercontent.com/patricksnape/forebay/main/docs/assets/forebay-wordmark.png" alt="Forebay" width="420"/>

**Data loading for GPU training in Python**

[Documentation](https://forebay.readthedocs.io/en/latest/) •
[Install](https://forebay.readthedocs.io/en/latest/getting-started/install/) •
[Quickstart](#quickstart) •
[Examples](https://forebay.readthedocs.io/en/latest/examples/) •
[Benchmarks](https://forebay.readthedocs.io/en/latest/performance/)

[![PyPI](https://img.shields.io/pypi/v/forebay?include_prereleases&label=PyPI)](https://pypi.org/project/forebay/)
[![Docs](https://readthedocs.org/projects/forebay/badge/?version=latest)](https://forebay.readthedocs.io)
[![crates.io](https://img.shields.io/crates/v/forebay-core?label=crates.io)](https://crates.io/crates/forebay-core)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://pypi.org/project/forebay/)
[![CI](https://github.com/patricksnape/forebay/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/patricksnape/forebay/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](https://github.com/patricksnape/forebay/blob/main/LICENSE)

</div>

Forebay is a Python data loader for GPU training. A seed and a step number determine
which samples go into a batch. Forebay can prepare the next batch while your model
trains, show you the exact crop from a step where the loss spiked, and resume at
the next step after a checkpoint.

Use Forebay with PyTorch, JAX, NumPy or another library that supports DLPack.
Read images, video, audio, text and tensors from local files or object stores.
You can combine them in one batch, for example to pair video clips with their
audio. On NVIDIA GPUs, Forebay can decode images and video and apply transforms
directly on the device.

## Install

You need CPython 3.12 or later. The [quickstart](#quickstart) runs on the CPU with NumPy,
which pip installs for you.

```sh
python -m pip install --pre forebay
```

For GPU image decoding and decompression, choose the extra that matches your NVIDIA
driver. For example, with CUDA 12, run `python -m pip install --pre "forebay[cu12]"`.
Use `cu13` for CUDA 13. The [installation guide](https://forebay.readthedocs.io/en/latest/getting-started/install/)
lists supported platforms and shows how to check your setup.

Forebay is in pre-release, so use `--pre` to install it. The API may change between
[releases](https://forebay.readthedocs.io/en/latest/help/changelog/).

## Quickstart

Suppose you have JPEGs in `data/images/`, with one folder per class, such as
`cat/` and `dog/`. If you don’t have images handy, you can
[generate a small dataset](https://forebay.readthedocs.io/en/latest/getting-started/first-pipeline/#prepare-the-images).

`forebay.index.files` records the image paths and labels in `data/ds` without
copying the images. On later runs you can open the dataset directly. The plan
chooses 64 images per step, and the pipeline crops, resizes and normalises them.

```python
import forebay

forebay.index.files(
    "data/ds",
    "data/images/**/*.jpg",
    fields_from_path=forebay.index.IMAGE_FOLDER,
)

dataset = forebay.Dataset("data/ds")
plan = forebay.Plan(dataset, global_batch_size=64, seed=0)

pipe = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    .transform(
        forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize()
    )
    .to_numpy()
)

for step, batch in pipe.epoch(0):
    images, labels = batch["image"], batch["label"]
    print(step, images.shape, images.dtype, labels.shape, labels.dtype)
    break
```

```text
0 (64, 3, 224, 224) float32 (64,) int64
```

The first number is the step, starting at zero. The batch contains 64 RGB images,
each 224 pixels high and 224 pixels wide. `labels[i]` is the class of `images[i]`.
Remove the `break` to read the rest of the epoch.

With the default shuffle, Forebay fills a short batch from the next epoch. If you
have fewer than 64 images, the first batch will contain repeats. Set
`last=forebay.Last.PARTIAL` in `forebay.Plan` to keep a smaller final batch.

### Use PyTorch on a GPU

If you have PyTorch and an NVIDIA GPU, change the output with `to_torch`.
This example computes the loss for a classifier that uses the average colour
of each image.

```python
import torch

device = "cuda:0"
pipe = pipe.to_torch(device)
model = torch.nn.Sequential(
    torch.nn.AdaptiveAvgPool2d(1),
    torch.nn.Flatten(),
    torch.nn.Linear(3, len(dataset.classes)),
).to(device)

for step, batch in pipe.epoch(0):
    logits = model(batch["image"])
    loss = torch.nn.functional.cross_entropy(logits, batch["label"])
```

The images and labels are already on the GPU. See the
[complete training loop](https://forebay.readthedocs.io/en/latest/examples/train/) for parameter updates,
evaluation and checkpoints.

### Inspect a run

Before training, `plan.view(steps=200).summary()` estimates the number and size of
the reads for the first 200 steps without opening the images. After training,
`pipe.explain()` reports how long the loop waited for data and suggests what to change.

```python
print(plan.view(steps=200).summary())
print(pipe.explain())
```

<a id="reproducible-to-the-pixel"></a>

### Reproduce a batch

If the loss spikes at step 42, use `pipe.batch_at(42)` to inspect the images and labels
from that step. This leaves your place in the training loop unchanged.

<details>
<summary>Check that a restart reproduces the same pixels</summary>

The example saves a checkpoint after step 1 and continues to step 2. It then checks
that both the restored pipeline and `batch_at(2)` produce the same pixels, including
the random crops and flips.

```python
import numpy as np

import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0)


def make_pipeline() -> forebay.Pipeline:
    return (
        forebay.Pipeline(plan, forebay.Image())
        .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
        .to_numpy()
    )


pipe = make_pipeline()
for step, batch in pipe.steps():
    if step == 1:
        state = pipe.state_dict()
    if step == 2:
        expected = batch["image"].copy()
        break

resumed = make_pipeline()
resumed.load_state_dict(state)
step, batch = next(resumed.steps())

assert step == 2
np.testing.assert_array_equal(batch["image"], expected)
np.testing.assert_array_equal(pipe.batch_at(2)["image"], expected)
print("Both batches match step 2.")
```

```text
Both batches match step 2.
```

</details>

For pixel comparisons, use the same decoder. CPU and GPU decoders can differ slightly.
See [Exact resume](https://forebay.readthedocs.io/en/latest/concepts/model/#exact-resume) for what you can
change between runs, including the number of GPUs.

## Benchmarks

These desktop benchmarks compare Forebay
with the optimised PyTorch loader for each workload. Both ran on a Ryzen 5 3600
and an RTX 2060 SUPER. Rates are medians of three runs of at least 20 seconds
after warm-up. Multipliers show throughput relative to optimised PyTorch.

<!-- zoo:desktop -->

| Workload | Optimised PyTorch | Forebay default | Tuned | Primed |
|---|---:|---:|---:|---:|
| [MONAI patches](https://forebay.readthedocs.io/en/latest/examples/medical_monai/#throughput) | 2,017/s | 3,064/s (1.52×) | 8,617/s (4.27×) | — |
| [CINIC-10 images](https://forebay.readthedocs.io/en/latest/examples/cinic10_lance/#throughput) | 49,355/s | 170,023/s (3.44×) | 172,989/s (3.50×) | 507,122/s (10.27×) |

<!-- /zoo:desktop -->

[Tuning](https://forebay.readthedocs.io/en/latest/concepts/tuning/) selected a 1 GiB
GPU cache for MONAI patches. For CINIC-10, [priming](https://forebay.readthedocs.io/en/latest/concepts/priming/)
prepared a copy of the images in PNG format and tuning chose settings for that copy.

These rates measure loading alone. Training benefits when the model spends time
[waiting for data](https://forebay.readthedocs.io/en/latest/concepts/explain/).
See the [A100 and Ryzen results](https://forebay.readthedocs.io/en/latest/performance/#throughput)
for all 26 workloads, including the original loaders and the benchmark method.

## Where to go next

- [Read your first batch](https://forebay.readthedocs.io/en/latest/getting-started/first-pipeline/) walks through the quickstart.
- [Migrating from PyTorch](https://forebay.readthedocs.io/en/latest/guides/migrate-pytorch/) shows how to replace a `DataLoader`.
- [Getting data in](https://forebay.readthedocs.io/en/latest/guides/ingest/) covers folders, WebDataset shards, TFRecords, Lance datasets and S3.
- The [guides](https://forebay.readthedocs.io/en/latest/guides/) cover individual data types, augmentation, custom loaders and training frameworks.
- [Concepts](https://forebay.readthedocs.io/en/latest/concepts/) explains how sampling, shuffling, caching and tuning affect performance.
- The [API reference](https://forebay.readthedocs.io/en/latest/reference/) lists the public classes and functions.

## Coding agents

The [Claude Code plugin](plugins/forebay/README.md) can convert an existing loader,
integrate a pipeline with a trainer and measure the effect of performance changes.
To install it, run the following command in Claude Code.

```text
/plugin install forebay --marketplace patricksnape/forebay
```

[AGENTS.md](AGENTS.md) covers both using Forebay and contributing to this repository.

## Repository layout

| Path | Contents |
|---|---|
| `python/` | Python package, native bindings and tests |
| `crates/` | Rust planner, runtime, decoders and GPU kernels |
| `docs/` | MkDocs site and runnable examples |
| `zoo/` | Training recipes, checks against the original loaders and benchmarks |
| `bench/` | Benchmarks and experiments |
| `plugins/forebay/` | Claude Code plugin |

The [developer guide in AGENTS.md](AGENTS.md#layout) lists the individual crates.

## Development

See [Building from source](https://forebay.readthedocs.io/en/latest/development/building/) for system dependencies.

```sh
cargo test
python -m pip install -e ./python
FOREBAY_GPU_TESTS=1 pytest -n 6 python/tests
```

To preview the documentation, run `python -m pip install -r docs/requirements.txt`
and `mkdocs serve`, then open [the local site](http://127.0.0.1:8000).
[Releasing](https://forebay.readthedocs.io/en/latest/development/release/) covers versioning and publishing.

## Why the name?

A forebay is a reservoir that keeps water ready for the turbines at a hydroelectric
plant. Forebay keeps batches ready for the GPU.

## License

Apache-2.0. See [LICENSE](https://github.com/patricksnape/forebay/blob/main/LICENSE) and [NOTICE](https://github.com/patricksnape/forebay/blob/main/NOTICE).
