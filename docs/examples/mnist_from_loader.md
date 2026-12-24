# Convert MNIST with from_loader { #data-no-source-reads-mnist-converted-with-from_loader }

What if no Forebay source reads your format? If you already have a loader that does, run
it once and store what it returns. MNIST is a small example. Its images come in a binary
format called IDX, which torchvision can read and Forebay cannot.

## What the original loader does { #what-the-canonical-loader-does }

`reference.py` is the loader of [PyTorch's MNIST
example](https://github.com/pytorch/examples/tree/acc295dc7b90714f1bf47f06004fc19a7fe235c4/mnist).
torchvision's `datasets.MNIST` parses the IDX files in Python. `ToTensor()` and
`Normalize((0.1307,), (0.3081,))` turn each image into a `float32` tensor, and a shuffled
`DataLoader` makes batches of 64.

## The Forebay pipeline

```python
--8<-- "zoo/mnist_from_loader/forebay_loader.py"
```

**Convert once.** `convert` passes torchvision's dataset to
[`forebay.ingest.from_loader`][forebay.ingest.from_loader], which writes every sample to a
new dataset. The schema stores each image as a raw `uint8` array
([`writer.Tensor`][forebay.writer.Tensor]) and each label as an `int64`. An image is only
784 bytes, so compressing it would save little and would have to be undone at every read.

**Train from the result.** `pipeline` reads the images with
[`forebay.Tensor`][forebay.Tensor] and normalises them on the GPU. All 60,000 take 45 MiB,
so they can stay in GPU memory if you set `forebay.tuning.Pools(gpu_pool_mb=)`.
`forebay.tune` tries this for you.

You can convert any loader in the same way. See [Bring your own
loader](../guides/custom-loaders.md).

## Checked against the original loader { #checked-against-the-canonical-loader }

`python zoo/mnist_from_loader/check.py MNIST_ROOT OUT` converts the 60,000 training
images, which takes 2.5 s on a Ryzen 5 3600. It then compares every sample with
torchvision's for the same index.

| | PyTorch example | Forebay |
|---|---|---|
| pixels | `ToTensor` + `Normalize` | equal for all 60,000 samples (max difference 2.4e-7) |
| labels | | equal for all 60,000 |
| an epoch | every sample once | every sample once |

## Throughput

The workload is batches of 64, delivered to the GPU. The machine had a Ryzen 5 3600 and an
RTX 2060 SUPER, and the data was in the page cache. To reproduce, run
`python zoo/mnist_from_loader/bench.py MNIST_ROOT OUT`.

| PyTorch example (8 workers) | Forebay after from_loader |
|---|---|
| 41,888/s | 169,969/s (x4.1) |

The PyTorch example uses one worker by default, which gives 8,824 samples/s. The table
shows it with 8.

## Caveats

`from_loader` stores what your loader returns. If `__getitem__` applies a random
augmentation, `from_loader` refuses to write the dataset, because every epoch would see
the same result. Move the augmentation to the training pipeline, where Forebay draws it
afresh for each sample.

## Upstream
[pytorch/examples](https://github.com/pytorch/examples/tree/acc295dc7b90714f1bf47f06004fc19a7fe235c4) at commit `acc295dc7b90714f1bf47f06004fc19a7fe235c4` (commit of 2025-09-01, the current head; no releases).

- The "upstream default" row runs torchvision's dataset and the example's transforms and settings.
- Upstream's own machine settings: 1 worker, persistent, `pin_memory=True`, batches of 64. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| transforms, dataset and `DataLoader` | [`mnist/main.py`, line 116](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/mnist/main.py#L116-L124) |
| workers and pinning | [`mnist/main.py`, line 109](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/mnist/main.py#L109-L112) |

Our loader does not differ from upstream's in anything but the tuned settings.
