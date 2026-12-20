# Data no source reads: MNIST converted with from_loader

## What the canonical loader does
`reference.py` is [PyTorch's MNIST example](https://github.com/pytorch/examples/tree/main/mnist) loader:
torchvision's `datasets.MNIST` parses MNIST's binary IDX files in Python, `ToTensor()` and
`Normalize((0.1307,), (0.3081,))` make float tensors, and a shuffled DataLoader batches 64.

## The forebay pipeline
```python
--8<-- "zoo/mnist_from_loader/forebay_loader.py"
```

- No source reads IDX files, so [`forebay.index.from_loader`][forebay.index.from_loader] runs torchvision's dataset
  once and writes its samples: the images as lossless PNG ([`writer.Image`][forebay.writer.Image]) and the labels.
- Training reads the written dataset with [`forebay.Image`][forebay.Image], one channel per pixel, and normalises it on the GPU.
- Any loader takes the same path: [Bring your own loader](../guides/custom-loaders.md).

## Checked against the canonical loader
`python zoo/mnist_from_loader/check.py MNIST_ROOT OUT` converts the 60,000 training images (2.5 s on a Ryzen 5
3600) and compares every delivered sample with torchvision's for the same index.

| | PyTorch example | forebay |
|---|---|---|
| pixels | `ToTensor` + `Normalize` | equal for all 60,000 samples (max difference 2.4e-7) |
| labels | | equal for all 60,000 |
| an epoch | every sample once | every sample once |

## Throughput
Batches of 64 to the GPU, the data in the page cache, on a Ryzen 5 3600 with an RTX 2060 SUPER. To reproduce,
run `python zoo/mnist_from_loader/bench.py MNIST_ROOT OUT`.

| PyTorch example (8 workers) | forebay after from_loader |
|---|---|
| 41,888/s | 169,969/s (x4.1) |

The example itself runs one worker (8,824/s).

## Caveats
`from_loader` writes what the loader returns, so a loader with random augmentation inside `__getitem__` is refused:
the augmentation moves to training, where forebay draws it per sample.
