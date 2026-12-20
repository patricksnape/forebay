<div align="center">
<p align="center">

<img src="https://raw.githubusercontent.com/patricksnape/forebay/main/docs/assets/forebay-wordmark.png" alt="Forebay" width="420"/>

**Fast, framework-agnostic data loading for GPU training on multimodal data.**<br/>
Images, video, audio, tensors and volumes, read in place from local disks or object stores.<br/>
Every read planned before training starts.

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

</p>
</div>

<hr/>

A forebay is the reservoir just upstream of a hydro plant's intake pipes, kept full so that the turbines never
starve. Forebay does the same for GPUs.

A training run's reads are known before it starts: the order of the samples, their crops and their augmentations
all come from a seed. Forebay takes that literally. A deterministic planner decides which bytes every rank reads at
every step, and a native Rust engine executes the plan. It reads only the byte ranges each sample needs, lands them
once in pinned memory, decodes on the GPU where it can, and hands batches to PyTorch, JAX or any DLPack consumer.

- **Your data where it is.** Index image folders, WebDataset shards, TFRecords, Lance datasets, videos or JSONL in
  place. Indexing writes a small manifest of byte ranges and copies nothing.
- **Decoded on the GPU.** JPEG with nvJPEG, video with NVDEC, and lossless images, flow and volumes with nvCOMP.
  Hybrid modes run CPU decoders alongside the GPU's.
- **Deterministic and resumable.** The same seed gives the same batches on any machine, with any thread count. A
  checkpoint taken on 8 GPUs resumes on 2.
- **Inspectable before you pay.** `plan.view()` shows the rows, bytes and requests of any future step without reading
  data or using a GPU, and `check()` finds plans the data cannot satisfy.
- **Explains itself.** `explain()` says whether the training loop waited on the loader, which stage limited it, and
  what to change, with the measurement behind each finding.
- **Primed for the plan.** `prime_for(pipe)` rewrites a dataset in the order and at the resolution the pipeline
  reads it, so a shuffled epoch becomes long sequential reads on object storage.
- **Batteries included.** Built-in, GPU-native augmentation (torchvision and timm semantics, RandAugment, Mixup,
  YOLO Mosaic), joint geometric transforms for masks, flow, points and boxes, landmark heatmaps, audio bucketing,
  3D patch sampling, and clips with synchronized audio and feature windows.

> [!NOTE]
> Forebay is in pre-release, so pip installs it only with `--pre`, and the API may still change. The
> [changelog](https://forebay.readthedocs.io/en/latest/help/changelog/) lists each release.

## Benchmarks

Each entry in the [loader zoo](https://forebay.readthedocs.io/en/latest/examples/) reproduces a published training recipe's input pipeline,
checks forebay's batches against the original loader's, and measures both. Samples per second, against the original
loader at its best `num_workers`, and forebay's best path for the recipe (as-is or primed):

| Recipe | Original loader | forebay | Speed-up |
|---|---|---|---|
| ImageNet classification with timm (RandAugment, erasing, Mixup) | 1,358/s | 17,772/s | **x13.1** |
| Optical flow with RAFT (Sintel pairs + flow) | 58/s | 1,110/s | **x19.2** |
| Medical segmentation with MONAI (3D patches) | 33/s | 1,227/s | **x37** |
| Robot policies with LeRobot (video frames + actions) | 950/s | 29,092/s | **x30.6** |
| Multi-camera capture (8 views, AVIF) | 16/s | 1,162/s | **x73** |
| Speech-to-video with TalkVerse (145 frames + audio) | 0.46/s | 5.47/s | **x11.8** |
| Detection with ultralytics YOLO (Mosaic, perspective, HSV) | 416/s | 4,179/s | **x10.1** |
| Speech recognition with Lhotse (budget batches) | 1,030/s | 2,613/s | **x2.5** |

Measured on one RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads), with the data in the page cache.
[Performance](https://forebay.readthedocs.io/en/latest/performance/) has every entry, with memory, time to the first batch and what limits each
one.

## Install

```sh
pip install --pre forebay              # a wheel for Linux (x86_64, aarch64), macOS (arm64) or Windows (x64)
pip install --pre "forebay[cu12]"      # with NVIDIA's GPU decode and nvCOMP runtime wheels (CUDA 12; cu13 for CUDA 13)
```

CPython 3.12 or newer. The wheels bundle FFmpeg and libjpeg-turbo; the GPU paths need an NVIDIA driver on Linux or
Windows, and load CUDA at run time. Without an NVIDIA GPU, as on macOS, pipelines run on the CPU with `to_numpy()`
or `to_torch("cpu")`; only GPU-specific options such as NVDEC need one. Other platforms build from the source
distribution. See
[Install](https://forebay.readthedocs.io/en/latest/getting-started/install/) and [Building from source](https://forebay.readthedocs.io/en/latest/development/building/).

## Quickstart

Index a folder of images in place, plan an epoch and read a batch:

```python
import forebay

forebay.index.files("data/ds", "data/images/**/*.jpg", fields_from_path=forebay.index.IMAGE_FOLDER)
dataset = forebay.Dataset("data/ds")
plan = forebay.Plan(dataset, global_batch_size=64, seed=0)
pipe = forebay.Pipeline(plan, forebay.Image()).transform(forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize()).to_numpy()

for step, batch in pipe.epoch(0):
    images, labels = batch["image"], batch["label"]
    print(step, images.shape, images.dtype, labels.shape, labels.dtype)
    break
```

On a GPU, deliver PyTorch tensors instead, decoded and augmented on the device:

```python
import torch

pipe = forebay.Pipeline(plan, forebay.Image()).transform(forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize()).to_torch("cuda:0")

for step, batch in pipe:
    loss = torch.nn.functional.cross_entropy(model(batch["image"]), batch["label"])
```

Look before you train, and ask what limited the run afterwards:

```python
print(plan.view(steps=200).summary())        # rows, bytes and requests per step, without reading data
pipe.explain()                               # after iterating: what limited the loader, and what to change
```

### Reproducible to the pixel

The plan and every random draw come from the seed, so a step's batch is the same however you reach it: in an
uninterrupted run, after a checkpoint restored in another process, or rebuilt on its own with `batch_at`. Crops,
flips and pixels included:

```python
import numpy as np

import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0)


def make() -> forebay.Pipeline:
    ops = (forebay.RandomResizedCrop(64), forebay.HFlip())
    return forebay.Pipeline(plan, forebay.Image()).transform(*ops).to_numpy()


seen = {}  # an uninterrupted run: steps 0 to 2
for step, batch in make():
    seen[step] = batch["image"].copy()
    if step == 2:
        break

stopped = make()  # a run stopped after step 1 and checkpointed
for step, batch in stopped:
    if step == 1:
        break
state = stopped.state_dict()

resumed = make()  # a new process: restore, and take the next step
resumed.load_state_dict(state)
step, batch = next(iter(resumed))

restored_same = np.array_equal(batch["image"], seen[2])
assert restored_same
print("restored step", step, "same pixels:", restored_same)
batch_at_same = np.array_equal(make().batch_at(2)["image"], seen[2])
assert batch_at_same
print("batch_at(2) same pixels:", batch_at_same)
```

```text
restored step 2 same pixels: True
batch_at(2) same pixels: True
```

[Exact resume](https://forebay.readthedocs.io/en/latest/concepts/model/#exact-resume) and [Before you
train](https://forebay.readthedocs.io/en/latest/guides/before-training/) show what this makes possible, from
resuming on another number of GPUs to rebuilding the batch behind a loss spike.

[Read your first batch](https://forebay.readthedocs.io/en/latest/getting-started/first-pipeline/) walks through this in detail, and
[Migrating from PyTorch](https://forebay.readthedocs.io/en/latest/guides/migrate-pytorch/) maps a `DataLoader` onto a pipeline.

## Where to go next

| | |
|---|---|
| [Getting data in](https://forebay.readthedocs.io/en/latest/guides/ingest/) | indexing files, shards, records, Lance datasets and videos in place |
| [Images](https://forebay.readthedocs.io/en/latest/guides/images/), [Video](https://forebay.readthedocs.io/en/latest/guides/video/), [Audio](https://forebay.readthedocs.io/en/latest/guides/audio/), [Tensors](https://forebay.readthedocs.io/en/latest/guides/tensors/) | the sources, and what each batch contains |
| [Augmentation](https://forebay.readthedocs.io/en/latest/guides/augment/) | GPU-native augmentation and joint geometric transforms |
| [Sampling and balance](https://forebay.readthedocs.io/en/latest/concepts/sampling/), [Shuffling and IO cost](https://forebay.readthedocs.io/en/latest/concepts/shuffle/) | weights, mixtures, rules, and what each order reads |
| [Priming](https://forebay.readthedocs.io/en/latest/concepts/priming/), [Reuse and caching](https://forebay.readthedocs.io/en/latest/concepts/reuse/) | laying data out for the plan, and every level of reuse |
| [Explain and check](https://forebay.readthedocs.io/en/latest/concepts/explain/), [Tuning](https://forebay.readthedocs.io/en/latest/concepts/tuning/) | finding the limit, and measuring settings for a machine |
| [Design](https://forebay.readthedocs.io/en/latest/concepts/design/) | why forebay works the way it does |

The documentation is at https://forebay.readthedocs.io, with a version for each release. To browse it locally,
run `pip install -r docs/requirements.txt && mkdocs serve` and open http://127.0.0.1:8000.

## Coding agents

For Claude Code, the forebay plugin adds two skills: `/forebay:convert-loader` turns an existing loader
(torch, timm, WebDataset, FFCV, DALI and others) into a forebay pipeline and proves the two deliver the same
data, and `/forebay:optimize-loader` speeds up a forebay pipeline by measurement. Install it with:

```
/plugin install forebay --marketplace patricksnape/forebay
```

[`AGENTS.md`](AGENTS.md) is the guide for any coding agent, both for using forebay and for working on this
repository ([plugins/forebay](plugins/forebay/README.md) describes the skills).

## Repository layout

| Path | Contents |
|---|---|
| `python/` | the Python package and its tests |
| `crates/forebay-core` | pinned arenas, buffers, the stage executor, backpressure and stats |
| `crates/forebay-plan` | the deterministic planner |
| `crates/forebay-io` | object-store transports and the read scheduler |
| `crates/forebay-manifest`, `crates/forebay-index` | the manifest format, and the media index of video and audio packets |
| `crates/forebay-runtime` | the services engines reuse: row planning and reads, window reads, batch delivery on the device or host with the batch's dataset fields, the decoded pool, the cache of remote reads, the dataset handle, the debug switches |
| `crates/forebay-image` | the image formats: the image engine and the `image_tiles` decoder |
| `crates/forebay-video` | the video format: the video engine (clips decoded on NVDEC or libavcodec, with their audio) |
| `crates/forebay-tensor` | the tensor formats: the tensor engine (precomputed tensors) and the `npy` decoder |
| `crates/forebay-tokens` | the token format: the token engine (windows of token shards, packed documents) |
| `crates/forebay-audio` | the audio format: the audio engine (audio clips as padded waveform batches) |
| `crates/forebay-boxes` | the box engine: boxes and grid windows cut from chunked arrays (3D patches of volumes, windows of Zarr v3 stores) |
| `crates/forebay-pipeline` | the join of several engines over one plan, settling every step's failures once across them |
| `crates/forebay-gpu` | GPU memory, decoders (NVDEC, nvJPEG) and kernels, with no knowledge of plans or indexes |
| `crates/forebay-augment` | the built-in augment stages: their GPU executors (augment, geometric, kernels) and their CPU counterparts |
| `crates/forebay-codec`, `crates/forebay-encode` | image, audio and lossless codecs, and video re-encoding |
| `crates/forebay-columns`, `crates/forebay-explain` | Arrow columns without pyarrow, and the performance model |
| `crates/forebay-source`, `crates/forebay-pointcloud` | the neutral source interface (engines, feeds, joins, failed examples) with the extension point for CPU decoders (unstable), and a point-cloud decoder built on it |
| `zoo/` | reproduced training recipes, each with a parity check and a benchmark |
| `plugins/forebay` | the Claude Code plugin: skills that convert loaders to forebay and optimize them |
| `docs/` | the documentation site (MkDocs) |
| `bench/` | benchmarks and design experiments |

## Development

```sh
cargo test                                   # the default members, without CUDA
pip install -e ./python                      # builds the extension with maturin
FOREBAY_GPU_TESTS=1 pytest -n 6 python/tests  # the Python suite, including the GPU tests
```

[Building from source](https://forebay.readthedocs.io/en/latest/development/building/) lists the system dependencies, and
[Releasing](https://forebay.readthedocs.io/en/latest/development/release/) covers versions and publishing.

## License

Apache-2.0. See [LICENSE](https://github.com/patricksnape/forebay/blob/main/LICENSE) and [NOTICE](https://github.com/patricksnape/forebay/blob/main/NOTICE).
