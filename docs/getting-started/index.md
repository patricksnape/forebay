# Getting started

Start on the CPU with 256 images you can generate yourself. You’ll load a batch as
NumPy arrays, check the random crops against the original files and use the same
images to train a small PyTorch model. The final example resumes from a checkpoint
and verifies that the model sees the same images in the same order.

1. [Install Forebay](install.md) and check your installation.
2. [Read your first batch](first-pipeline.md) from a folder of JPEGs.
3. [See your data](see-your-data.md) to check the crops, flips and labels.
4. [Choose an output](outputs.md) for NumPy, PyTorch, JAX or another library that supports DLPack.
5. [Train a model](../examples/train.md), evaluate it and resume from a checkpoint.

## If you already have a training loop

The [PyTorch migration guide](../guides/migrate-pytorch.md) shows how to replace a
`DataLoader` and where to put your own Python transforms. If a framework such as
Lightning or the Transformers `Trainer` runs the loop for you, see
[Training frameworks](../guides/trainers.md). You can also
[convert a loader with a coding agent](../guides/agents.md).

Forebay needs to know which samples it can draw before an epoch starts. If you read
a live stream of unknown length or choose samples based on the result of each step,
check the [limits of the migration](../guides/migrate-pytorch.md#what-has-no-forebay-equivalent).
