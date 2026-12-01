<div align="center">
<p align="center">

<img src="docs/assets/forebay-wordmark.png" alt="Forebay" width="420"/>

**Fast, framework-agnostic data loading for GPU training on multimodal data.**<br/>
Images, video, audio, tensors and volumes, read in place from local disks or object stores.<br/>
Every read planned before training starts.

[Documentation](docs/index.md) •
[Install](docs/getting-started/install.md) •
[Quickstart](#quickstart) •
[Examples](docs/examples/index.md) •
[Benchmarks](docs/performance/index.md)

[![PyPI](https://img.shields.io/pypi/v/forebay?include_prereleases&label=PyPI)](https://pypi.org/project/forebay/)
[![crates.io](https://img.shields.io/crates/v/forebay-engine?label=crates.io)](https://crates.io/crates/forebay-engine)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://pypi.org/project/forebay/)
[![CI](https://github.com/patricksnape/forebay/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/patricksnape/forebay/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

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
- **Inspectable before you pay.** `plan_view()` shows the rows, bytes and requests of any future step without reading
  data or using a GPU, and `check()` finds plans the data cannot satisfy.
- **Explains itself.** `explain()` says whether the training loop waited on the loader, which stage limited it, and
  what to change, with the measurement behind each finding.
- **Primed for the plan.** `prime_for(pipe)` rewrites a dataset in the order and at the resolution the pipeline
  reads it, so a shuffled epoch becomes long sequential reads on object storage.
- **Batteries included.** Built-in, GPU-native augmentation (torchvision and timm semantics, RandAugment, Mixup,
  YOLO Mosaic), joint geometric transforms for masks, flow, points and boxes, landmark heatmaps, audio bucketing,
  3D patch sampling, and clips with synchronized audio and feature windows.

> [!NOTE]
> Forebay is a pre-release (0.1.0rc1). The API may still change, and PyPI has a source distribution only, so
> installing builds from source.

## Benchmarks

Each entry in the [loader zoo](docs/examples/index.md) reproduces a published training recipe's input pipeline,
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
[Performance](docs/performance/index.md) has every entry, with memory, time to the first batch and what limits each
one.

## Install

```sh
pip install --pre forebay              # builds from source: needs Rust, the CUDA toolkit, FFmpeg and libjpeg-turbo 3
pip install --pre "forebay[cu12]"      # with NVIDIA's nvJPEG and nvCOMP runtime wheels (CUDA 12; cu13 for CUDA 13)
```

CPython 3.12 or newer on Linux or Windows. Without an NVIDIA GPU, pipelines run on the CPU with `to_numpy()` or
`to_torch("cpu")`; only GPU-specific options such as NVDEC need one. See
[Install](docs/getting-started/install.md) and [Building from source](docs/development/building.md).

## Quickstart

Index a folder of images in place, plan an epoch and read a batch:

```python
import forebay

forebay.index.files("data/ds", "data/images/**/*.jpg", label="parent")
dataset = forebay.Dataset("data/ds")
plan = forebay.Plan(dataset, batch=64, seed=0)
pipe = forebay.Pipeline(plan).image(size=224).augment(forebay.Normalize()).to_numpy()

for step, batch in pipe.epoch(0):
    images, labels = batch["image"], batch["label"]
    print(step, images.shape, images.dtype, labels.shape, labels.dtype)
    break
```

On a GPU, deliver PyTorch tensors instead, decoded and augmented on the device:

```python
import torch

pipe = forebay.Pipeline(plan).image(size=224).augment(forebay.Normalize()).to_torch("cuda:0")

for step, batch in pipe:
    loss = torch.nn.functional.cross_entropy(model(batch["image"]), batch["label"])
```

Look before you train, and ask what limited the run afterwards:

```python
print(pipe.plan_view(steps=200).summary())   # rows, bytes and requests per step, without reading data
pipe.explain()                               # after iterating: what limited the loader, and what to change
```

[Read your first batch](docs/getting-started/first-pipeline.md) walks through this in detail, and
[Migrating from PyTorch](docs/guides/migrate-pytorch.md) maps a `DataLoader` onto a pipeline.

## Where to go next

| | |
|---|---|
| [Getting data in](docs/guides/ingest.md) | indexing files, shards, records, Lance datasets and videos in place |
| [Images](docs/guides/images.md), [Video](docs/guides/video.md), [Audio](docs/guides/audio.md), [Tensors](docs/guides/tensors.md) | the lanes, and what each batch contains |
| [Augmentation](docs/guides/augment.md) | GPU-native augmentation and joint geometric transforms |
| [Sampling and balance](docs/concepts/sampling.md), [Shuffling and IO cost](docs/concepts/shuffle.md) | weights, mixtures, rules, and what each order reads |
| [Priming](docs/concepts/priming.md), [Reuse and caching](docs/concepts/reuse.md) | laying data out for the plan, and every level of reuse |
| [Explain and check](docs/concepts/explain.md), [Tuning](docs/concepts/tuning.md) | finding the limit, and measuring settings for a machine |
| [Design](docs/concepts/design.md) | why forebay works the way it does |

To browse the documentation locally, run `pip install mkdocs-material "mkdocstrings[python]" && mkdocs serve` and
open http://127.0.0.1:8000.

## Repository layout

| Path | Contents |
|---|---|
| `python/` | the Python package and its tests |
| `crates/forebay-core` | pinned arenas, buffers, the stage executor, backpressure and stats |
| `crates/forebay-plan` | the deterministic planner |
| `crates/forebay-io` | object-store transports and the read scheduler |
| `crates/forebay-manifest`, `crates/forebay-index` | the manifest format, and the media index of video and audio packets |
| `crates/forebay-engine` | the lanes: planned reads to decoded GPU batches |
| `crates/forebay-cuda`, `crates/forebay-cpu` | GPU decode and transforms, and their CPU counterparts |
| `crates/forebay-image`, `crates/forebay-audio`, `crates/forebay-codec`, `crates/forebay-encode` | image, audio and lossless codecs, and video re-encoding |
| `crates/forebay-columns`, `crates/forebay-explain` | Arrow columns without pyarrow, and the performance model |
| `zoo/` | reproduced training recipes, each with a parity check and a benchmark |
| `docs/` | the documentation site (MkDocs) |
| `bench/` | benchmarks and design experiments |

## Development

```sh
cargo test                                   # the default members, without CUDA
pip install -e ./python                      # builds the extension with maturin
FOREBAY_GPU_TESTS=1 pytest python/tests      # the Python suite, including the GPU tests
```

[Building from source](docs/development/building.md) lists the system dependencies, and
[Releasing](docs/development/release.md) covers versions and publishing.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
