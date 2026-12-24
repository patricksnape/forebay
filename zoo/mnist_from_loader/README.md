# Data no engine reads: MNIST converted with `from_loader`

## Original loader

[PyTorch's MNIST example](https://github.com/pytorch/examples/tree/acc295dc7b90714f1bf47f06004fc19a7fe235c4/mnist) (`reference.py`):
torchvision's `datasets.MNIST`, which parses MNIST's own binary IDX files in Python, with `ToTensor()` and
`Normalize((0.1307,), (0.3081,))`, in a shuffled DataLoader of 64.

## Forebay pipeline

No engine reads IDX files, so `forebay.ingest.from_loader` runs torchvision's dataset once (no transform:
`(PIL image, label)` pairs) and writes its samples under a schema, the images as raw uint8 arrays
(`forebay.writer.Tensor`) and the labels as int64. Training reads that dataset with the tensor engine and
normalises it as the example does. The same path takes any loader: a custom
`Dataset` over a format of your own is written once and read natively.

## Data

MNIST's training split as torchvision downloads it (`torchvision.datasets.MNIST(root, download=True)`;
60,000 images of 28 x 28).

## Check

`python zoo/mnist_from_loader/check.py MNIST_ROOT OUT`:

| | PyTorch example | Forebay |
|---|---|---|
| conversion | | `from_loader` writes the 60,000 samples in 2.5 s (Ryzen 5 3600) |
| pixels | `ToTensor` + `Normalize` | equal for all 60,000 samples (max difference 2.4e-7, float rounding) |
| labels | | equal for all 60,000 |
| an epoch | every sample once | every sample once |

## Throughput

`python zoo/mnist_from_loader/bench.py MNIST_ROOT OUT`, B 64 to the GPU, warm (Ryzen 5 3600,
RTX 2060 SUPER):

| PyTorch example (8 workers; it ships with 1: 8,824/s) | Forebay after `from_loader` |
|---|---|
| 41,888/s | 169,969/s (x4.1) |

## Differences

- `from_loader` stores what the loader returns, so random augmentation belongs in the training pipeline, not in
  `__getitem__`.

## Upstream
[pytorch/examples](https://github.com/pytorch/examples/tree/acc295dc7b90714f1bf47f06004fc19a7fe235c4) at commit `acc295dc7b90714f1bf47f06004fc19a7fe235c4` (commit of 2025-09-01, the current head; no releases).

- The "upstream default" row runs torchvision's dataset and the example's transforms and settings.
- Upstream's own machine settings: 1 worker, persistent, `pin_memory=True`, batches of 64. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| transforms, dataset and `DataLoader` | [`mnist/main.py`, line 116](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/mnist/main.py#L116-L124) |
| workers and pinning | [`mnist/main.py`, line 109](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/mnist/main.py#L109-L112) |

Our loader does not differ from upstream's in anything but the tuned settings.
