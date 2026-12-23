# Image classification: CINIC-10 from its Lance release (lance-deeplearning-recipes)

Canonical: the [lance-deeplearning-recipes image classification example](https://github.com/lancedb/lance-deeplearning-recipes/tree/27ddd608177205cc6f6fc9302f38b2d9df6dd56c/examples/image-classification)
(`reference.py`, its `CustomImageDataset` and transforms as written). Each item is one Lance `take`,
decoded with PIL; torchvision resizes to 32 x 32, flips and normalises; a torch DataLoader shuffles and
batches 64.

forebay: the same Lance dataset, indexed in place. Its images are a plain binary column in Lance's legacy
file format, so the manifest gives each PNG as a byte range and nothing is copied. The image engine decodes,
and `.transform` flips and normalises on the GPU. forebay codes the string label by its sorted class names,
which are the recipe's `CLASSES`.

Data: the [CINIC-10 Lance dataset on Kaggle](https://www.kaggle.com/datasets/vipulmaheshwarii/cinic-10-lance-dataset)
(CC0). One split is enough: `cinic_test.lance` is 90,000 images in 253 MB.

Check (`python zoo/cinic10_lance/check.py cinic_test.lance`), 40 batches of 64:

| | recipe | forebay |
|---|---|---|
| rows | | the training and test inputs deliver the same rows |
| labels | `CLASSES.index(label)` | equal for all 2,560 rows |
| pixels (test transform) | ToTensor, Resize, Normalize | max difference 4.8e-7 |
| training input | flip p 0.5 | the test input or its mirror for every row; flip rate 0.505 |

Throughput (`python zoo/cinic10_lance/bench.py cinic_test.lance BAKE_DIR`), B 64, the machine under
other load (load average about 6):

| canonical (recipe, 12 workers) | as-is (Lance, in place) | primed + tuned |
|---|---|---|
| 9,683/s | 83,593/s (x8.6) | 89,717/s (x9.3) |

The images are 32 x 32 PNGs of about 2.8 KB, so decoding is cheap and forebay is limited by its per-batch
host time at batch 64: the stages on the training thread take about a third of its wait, and its decode
threads are 6% busy primed.

Gap found and fixed: forebay coded a string column in order of first appearance, so a dataset and its primed dataset
gave the same class different codes. Codes now follow the sorted values.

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
