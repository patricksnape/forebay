# Read CINIC-10 from Lance { #cinic-10-from-its-lance-release }

If your images are already in a Lance dataset, you may be able to train from it without
converting anything. This example reads the published Lance release of CINIC-10, a set of
32 x 32 images in ten classes, and gives the same inputs as the recipe it comes with.

## What the original loader does { #what-the-canonical-loader-does }

The original loader is the image classification example of
[lance-deeplearning-recipes](https://github.com/lancedb/lance-deeplearning-recipes/tree/27ddd608177205cc6f6fc9302f38b2d9df6dd56c/examples/image-classification).
Its `CustomImageDataset` reads one row per item with Lance's `take` and decodes the PNG
with PIL. It then applies torchvision's resize to 32 x 32, a random horizontal flip and
normalisation. A torch `DataLoader` shuffles the items into batches of 64.

## The Forebay pipeline

```python
--8<-- "zoo/cinic10_lance/forebay_loader.py"
```

**Why can Forebay read this dataset in place?** Its images are a plain binary column in
Lance's legacy file format, which stores each value as raw bytes. The
[manifest](../concepts/manifest.md) records every PNG as a byte range in the Lance file.
Building it for the 90,000 rows of the test split takes 0.06 s. [Lance datasets written
elsewhere](../guides/ingest.md#lance-datasets) describes which layouts work.

[`forebay.Image`][forebay.Image] decodes each image whole, and
[`Pipeline.transform`][forebay.Pipeline.transform] flips and normalises the batch on the
GPU.

**What do the labels mean?** The dataset stores class names as strings.
[`forebay.Fields`][forebay.Fields] delivers them as integers that number the sorted names.
The recipe's `CLASSES` list is in the same order, so the integers match its class indices.

## Checked against the original loader { #checked-against-the-canonical-loader }

`python zoo/cinic10_lance/check.py cinic_test.lance` runs the check. For every row Forebay
delivers, the recipe's own dataset class provides the label and the pixels to compare
with.

| | recipe | Forebay |
|---|---|---|
| labels | `CLASSES.index(label)` | equal for all 2,560 rows |
| pixels, test transform | ToTensor, Resize, Normalize | largest difference 4.8e-7 |
| training input | random flip, p = 0.5 | the test input or its mirror for every row; flip rate 0.505 |

## Throughput

The workload is the 90,000 images of the test split, in the recipe's batches of 64.
See [Performance](../performance/index.md#method) for the timing and memory measurements.

<!-- zoo:rates -->

=== "A100"

    A100 40 GB with 16 CPU cores. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (21 workers) | 16,157/s | 0.49× | 1.25 GiB | 0.00 GiB | 0.83 s |
    | Optimised PyTorch (11 workers) | 33,113/s | 1.00× | 5.84 GiB | 0.00 GiB | 8.10 s |
    | Forebay default | 57,352/s | 1.73× | 0.13 GiB | 0.00 GiB | 0.06 s |
    | Forebay primed | 130,218/s | 3.93× | 0.35 GiB | 0.00 GiB | 0.20 s |

=== "Local Ryzen"

    Ryzen 5 3600 with an RTX 2060 SUPER. Each repeat ran for at least 20 s.

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (12 workers) | 13,579/s | 0.28× | 0.23 GiB | 0.00 GiB | 0.63 s |
    | Optimised PyTorch (16 workers) | 49,355/s | 1.00× | 7.07 GiB | 0.00 GiB | 5.78 s |
    | Forebay default | 170,023/s | 3.44× | 0.10 GiB | 0.00 GiB | 0.08 s |
    | Forebay tuned | 172,989/s | 3.50× | 0.10 GiB | 0.00 GiB | 0.08 s |
    | Forebay primed | 507,122/s | 10.27× | 0.10 GiB | 0.00 GiB | 0.25 s |

<!-- /zoo:rates -->

On the Ryzen desktop, `prime_for` selected PNG over FBZC for the 32 × 32 images.
The A100 run used a separate primed copy.

## Caveats

The recipe's loader needs `pylance`. Forebay reads this dataset with its own Lance
support.

## Upstream
[lancedb/lance-deeplearning-recipes](https://github.com/lancedb/lance-deeplearning-recipes/tree/27ddd608177205cc6f6fc9302f38b2d9df6dd56c) at commit `27ddd608177205cc6f6fc9302f38b2d9df6dd56c` (commit of 2025-06-09, the current head; no releases).

- The "upstream default" row runs the notebook's dataset class, copied.
- Upstream's own machine settings: no workers, batches of 64. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| dataset, `__getitem__` | [`examples/image-classification/image-classification.ipynb`, line 337](https://github.com/lancedb/lance-deeplearning-recipes/blob/27ddd608177205cc6f6fc9302f38b2d9df6dd56c/examples/image-classification/image-classification.ipynb?plain=1#L337-L358) |
| transforms | [`examples/image-classification/image-classification.ipynb`, line 268](https://github.com/lancedb/lance-deeplearning-recipes/blob/27ddd608177205cc6f6fc9302f38b2d9df6dd56c/examples/image-classification/image-classification.ipynb?plain=1#L268-L273) |
| `DataLoader` | [`examples/image-classification/image-classification.ipynb`, line 507](https://github.com/lancedb/lance-deeplearning-recipes/blob/27ddd608177205cc6f6fc9302f38b2d9df6dd56c/examples/image-classification/image-classification.ipynb?plain=1#L507) |

Where our loader differs from upstream's:

- `pin_memory=True`, and persistent workers where the sweep picks any
