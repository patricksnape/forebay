# Data no engine reads: MNIST converted with `from_loader`

Canonical: [PyTorch's MNIST example](https://github.com/pytorch/examples/tree/main/mnist) (`reference.py`):
torchvision's `datasets.MNIST`, which parses MNIST's own binary IDX files in Python, with `ToTensor()` and
`Normalize((0.1307,), (0.3081,))`, in a shuffled DataLoader of 64.

forebay: no engine reads IDX files, so `forebay.index.from_loader` runs torchvision's dataset once (no transform:
`(PIL image, label)` pairs) and writes its samples under a schema, the images as lossless PNG
(`forebay.writer.Image()`) and the labels as int64. Training reads that dataset with the image engine
(`forebay.Pixels(channels=1)`) and normalises it as the example does. The same path takes any loader: a custom
`Dataset` over a format of your own is written once and read natively.

Data: MNIST's training split as torchvision downloads it (`torchvision.datasets.MNIST(root, download=True)`;
60,000 images of 28 x 28).

Check (`python zoo/mnist_from_loader/check.py MNIST_ROOT OUT`):

| | PyTorch example | forebay |
|---|---|---|
| conversion | | `from_loader` writes the 60,000 samples in 2.5 s (Ryzen 5 3600) |
| pixels | `ToTensor` + `Normalize` | equal for all 60,000 samples (max difference 2.4e-7, float rounding) |
| labels | | equal for all 60,000 |
| an epoch | every sample once | every sample once |

Throughput (`python zoo/mnist_from_loader/bench.py MNIST_ROOT OUT`), B 64 to the GPU, warm (Ryzen 5 3600,
RTX 2060 SUPER):

| PyTorch example (8 workers; it ships with 1: 8,824/s) | forebay after `from_loader` |
|---|---|
| 41,888/s | 169,969/s (x4.1) |

Gaps found and fixed: datasets that `forebay.writer` wrote recorded no image sizes, so the image engine needed a
sizing transform even for images of one size; the writer now records `width` and `height` for the first image
column, as `forebay.index.files` does.
