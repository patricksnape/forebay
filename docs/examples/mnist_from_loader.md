# Data no source reads: MNIST converted with from_loader

## What the canonical loader does
`reference.py` is [PyTorch's MNIST example](https://github.com/pytorch/examples/tree/acc295dc7b90714f1bf47f06004fc19a7fe235c4/mnist) loader:
torchvision's `datasets.MNIST` parses MNIST's binary IDX files in Python, `ToTensor()` and
`Normalize((0.1307,), (0.3081,))` make float tensors, and a shuffled DataLoader batches 64.

## The Forebay pipeline
```python
--8<-- "zoo/mnist_from_loader/forebay_loader.py"
```

- No source reads IDX files, so [`forebay.ingest.from_loader`][forebay.ingest.from_loader] runs torchvision's dataset
  once and writes its samples: the images as raw uint8 arrays ([`writer.Tensor`][forebay.writer.Tensor]) and the
  labels. At 784 bytes an image, storing them encoded would save little and cost a decode.
- Training reads the written dataset with [`forebay.Tensor`][forebay.Tensor] and normalises it on the GPU. The
  images take 45 MiB, so `forebay.tuning.Pools(gpu_pool_mb=)` can keep all of them there; `forebay.tune` tries it.
- Any loader takes the same path: [Bring your own loader](../guides/custom-loaders.md).

## Checked against the canonical loader
`python zoo/mnist_from_loader/check.py MNIST_ROOT OUT` converts the 60,000 training images (2.5 s on a Ryzen 5
3600) and compares every delivered sample with torchvision's for the same index.

| | PyTorch example | Forebay |
|---|---|---|
| pixels | `ToTensor` + `Normalize` | equal for all 60,000 samples (max difference 2.4e-7) |
| labels | | equal for all 60,000 |
| an epoch | every sample once | every sample once |

## Throughput
Batches of 64 to the GPU, the data in the page cache, on a Ryzen 5 3600 with an RTX 2060 SUPER. To reproduce,
run `python zoo/mnist_from_loader/bench.py MNIST_ROOT OUT`.

| PyTorch example (8 workers) | Forebay after from_loader |
|---|---|
| 41,888/s | 169,969/s (x4.1) |

The example itself runs one worker (8,824/s).

## Caveats
`from_loader` writes what the loader returns, so a loader with random augmentation inside `__getitem__` is refused:
the augmentation moves to training, where Forebay draws it per sample.

## Upstream
[pytorch/examples](https://github.com/pytorch/examples/tree/acc295dc7b90714f1bf47f06004fc19a7fe235c4) at commit `acc295dc7b90714f1bf47f06004fc19a7fe235c4` (commit of 2025-09-01, the current head; no releases).

- The "upstream default" row runs torchvision's dataset and the example's transforms and settings.
- Upstream's own machine settings: 1 worker, persistent, `pin_memory=True`, batches of 64. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| transforms, dataset and `DataLoader` | [`mnist/main.py`, line 116](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/mnist/main.py#L116-L124) |
| workers and pinning | [`mnist/main.py`, line 109](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/mnist/main.py#L109-L112) |

Our loader does not differ from upstream's in anything but the tuned settings.
