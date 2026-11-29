# CINIC-10 from its Lance release

## What the canonical loader does

The canonical loader is the image classification example of
[lance-deeplearning-recipes](https://github.com/lancedb/lance-deeplearning-recipes/tree/main/examples/image-classification),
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
  ([Lance datasets written elsewhere](../guides/ingest.md#lance-datasets-written-elsewhere)). Building it for
  the 90,000-row test split takes 0.06 s.
- [`Pipeline.image`][forebay.Pipeline.image] decodes the 32 x 32 images whole, and
  [`Pipeline.augment`][forebay.Pipeline.augment] flips and normalises them on the GPU.
- [`Pipeline.fields`][forebay.Pipeline.fields] delivers the string label as category codes, and a map stage
  turns them into the recipe's class indices.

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
samples/s in steady state, the median of alternating runs, on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600
(6 cores, 12 threads) and the data in the page cache. Other work was running on the machine at the time, at
a load average of about 6. "As-is" is forebay on the Lance dataset indexed in place with default settings.
"Baked + tuned" is forebay on data prepared with [`bake_for`][forebay.bake_for], with settings from
[`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

| canonical (recipe, 12 workers) | as-is | baked + tuned |
|---|---|---|
| 9,683/s | 83,593/s (x8.6) | 89,717/s (x9.3) |

The images are 32 x 32 PNGs of about 2.8 KB, so decoding is cheap. At batch 64, forebay is limited by its
per-batch host time: the stages on the training thread take about a third of its wait, and its decode
threads are 6% busy on the bake. A larger batch would raise its rate further.

## Caveats

- forebay codes a string column in order of first appearance, and a pipeline cannot choose that order, so
  the loader maps the codes to the recipe's class indices in a map stage.
- The recipe's loader needs `pylance`; forebay reads the dataset with its own built-in Lance support.
