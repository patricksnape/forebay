# Getting started

forebay works with datasets whose samples can be indexed before training. It is a good fit when
decoding media, aligning video with audio or features, or making many small reads is slowing down
a training loop. A custom Python transform can run inside the pipeline.

For a live stream of unknown length or a sampler that changes after every model step, see the
[limits of the PyTorch migration](../guides/migrate-pytorch.md#what-has-no-forebay-equivalent).
If a trainer manages placement or sharding for you, see
[Training frameworks](../guides/trainers.md): Lightning, Fabric, Accelerate, the Transformers `Trainer`, Keras 3 and
JAX.

1. [Install forebay](install.md) for CPython 3.12 or later and check which devices it can use.
2. [Read your first batch](first-pipeline.md) from a folder of JPEG images. The example runs on the CPU with NumPy and includes a PyTorch variant for CUDA.
3. [See your data](see-your-data.md): draw a batch beside its source files, and check that it is well shuffled.
4. [Choose an output](outputs.md) for PyTorch, JAX, NumPy or a DLPack consumer.
5. [Train a model](../examples/train.md) with separate training and evaluation pipelines, then resume from a checkpoint.

To move an existing loader to forebay with a coding agent, see [Coding agents](../guides/agents.md).
