# Image classification: CINIC-10 from its Lance release (lance-deeplearning-recipes)

Canonical: the [lance-deeplearning-recipes image classification example](https://github.com/lancedb/lance-deeplearning-recipes/tree/main/examples/image-classification)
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
