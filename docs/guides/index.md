# Guides

If you’re new to Forebay, start by [reading your first batch](../getting-started/first-pipeline.md).
If you already use a PyTorch `DataLoader`, the [migration guide](migrate-pytorch.md)
shows how to adapt your code and compare the two loaders.

## Prepare a dataset

- [Getting data in](ingest.md) helps you choose between indexing your files in place and writing a new dataset.
- [Annotations](annotations.md) shows how to filter and sample rows using labels and other attributes.
- [Bring your own loader](custom-loaders.md) covers reusing an existing loader and decoding data in Python.
- [Custom formats](custom-formats.md) walks through a point cloud decoder written in Rust.

## Read different types of data

| Data | What you can do |
|---|---|
| [Images](images.md) | Crop and resize images, group them by aspect ratio or read image pairs. |
| [Video](video.md) | Sample clips, choose a decoder and combine views from several cameras. |
| [Clips stored as images](clips.md) | Group JPEG frames into clips. |
| [Audio](audio.md) | Resample audio and group clips by duration. |
| [Text](text.md) | Tokenize captions and vary the tags in each sample. |
| [Language models](language-models.md) | Sample windows of tokens for pretraining or prepare examples for fine-tuning. |
| [Tensor columns](tensors.md) | Load vectors, pad sequences and align features with video clips. |
| [Chunked arrays](arrays.md) | Read windows of a Zarr v3 array and reuse decoded chunks. |

## Check a pipeline

- [Before you train](before-training.md) shows how to inspect a batch, check sampling rules and estimate memory use.
- [Can you trust the order?](plan-quality.md) compares your sample order with a full shuffle.
- [Querying the plan](plan-view.md) uses SQL to inspect labels, repeats and read requests.
- [Logging](logging.md) explains what Forebay records and how to save the log.

## Train a model

- [Transforms](augment.md) covers augmentation and keeping masks, boxes and other targets aligned with images.
- [Training frameworks](trainers.md) shows how to use Forebay with Lightning, Fabric, Accelerate, the Transformers `Trainer`, Keras or JAX.
- [Multi-GPU](multi-gpu.md) explains how to split a batch across GPUs and resume training.
- [Custom kernels and `.map`](kernels.md) shows how to add Triton, CUDA or Python code to a pipeline.
- [Raw pointers and streams](dlpack.md) explains how to share a GPU buffer with another library.
- [Coding agents](agents.md) describes the Claude Code plugin and how to check its changes.
