# CINIC-10 from its Lance release

## What the canonical loader does

The canonical loader is the image classification example of
[lance-deeplearning-recipes](https://github.com/lancedb/lance-deeplearning-recipes/tree/27ddd608177205cc6f6fc9302f38b2d9df6dd56c/examples/image-classification),
which trains on CINIC-10 stored as a Lance dataset. Its `CustomImageDataset` reads one row per item with
Lance's `take`, decodes the PNG with PIL, and applies torchvision's resize to 32 x 32, a random horizontal
flip and normalisation. A torch DataLoader shuffles and batches 64 images.

## The forebay pipeline

```python
--8<-- "zoo/cinic10_lance/forebay_loader.py"
```

- forebay reads the same Lance dataset without converting it. Its images are a plain binary column in
  Lance's legacy file format, which stores each value as raw bytes, so the
  [manifest](../concepts/manifest.md) records every PNG as a byte range in the Lance file
  ([Lance datasets written elsewhere](../guides/ingest.md#lance-datasets)). Building it for
  the 90,000-row test split takes 0.06 s.
- [`forebay.Image`][forebay.Image] decodes the 32 x 32 images whole, and
  [`Pipeline.transform`][forebay.Pipeline.transform] flips and normalises them on the GPU.
- [`forebay.Fields`][forebay.Fields] delivers the string label as category codes, numbering the sorted class names. Those are
  the recipe's `CLASSES`, so the codes are its class indices.

## Checked against the canonical loader

`python zoo/cinic10_lance/check.py cinic_test.lance` runs the check. For every row forebay delivers, the
recipe's own dataset class provides the label and the pixels.

| | recipe | forebay |
|---|---|---|
| labels | `CLASSES.index(label)` | equal for all 2,560 rows |
| pixels, test transform | ToTensor, Resize, Normalize | largest difference 4.8e-7 |
| training input | random flip, p = 0.5 | the test input or its mirror for every row; flip rate 0.505 |

## Throughput

The workload is the 90,000-image test split of the Lance release at the recipe's batch of 64. Figures are
samples/s in steady state, the median of alternating runs, on an A100-SXM4-80GB with 16 CPU cores and 64 GiB of RAM (Modal) and the data in the page cache. Other work was running on the machine at the time, at
a load average of about 6. "As-is" is forebay on the Lance dataset indexed in place with default settings.
"Primed + tuned" is forebay on data prepared with [`prime_for`][forebay.priming.prime_for], with settings from
[`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

| loader | rate | vs canonical | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| recipe (Lance take + PIL, workers 12) | 14,671/s |  | 0.8 GB | 0.0 GB | 0.53 s |
| forebay as-is (Lance, in place) | 59,696/s | x4.1 | 0.0 GB | 0.0 GB | 0.06 s |
| forebay primed + tuned | 61,635/s | x4.2 | 0.0 GB | 0.0 GB | 0.06 s |

The images are 32 x 32 PNGs of about 2.8 KB, so decoding is cheap. At batch 64, forebay is limited by its
per-batch host time: the stages on the training thread take about a third of its wait, and the GPU is 5% (as-is) to 44% (primed) busy.
A larger batch would raise its rate further.

## Caveats

- The recipe's loader needs `pylance`; forebay reads the dataset with its own built-in Lance support.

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
