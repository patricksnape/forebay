# Read your first batch

Start with a folder of JPEGs, one subdirectory per class, and read a batch of 64 labelled images.
The example uses NumPy on the CPU. Once it works, you can send the same batch to a CUDA device.

## Prepare the images

[Install forebay](install.md) first. If you already have images in `data/images/<class>/*.jpg`,
skip to the next section. To generate a small dataset, install Pillow with
`python -m pip install Pillow` and run the following code in an empty working directory.
It creates 256 images split evenly across four classes.

```python
--8<-- "snippets/make_toy_images.py"
```

## Read a batch

Run this code in the same directory as the previous example.

```python
--8<-- "snippets/first_pipeline.py"
```

```text
0 (64, 3, 224, 224) float32 (64,) int64
```

## What `data/ds` is

`data/ds` is the dataset: a directory that `index.files` creates to hold the dataset's
[manifest](../concepts/manifest.md). The manifest is one file, `data/ds/_forebay/v00000001.penstock`, holding a few
small Arrow tables that list each image's path and label. Each image's label comes from the name of its parent
directory, so the four class folders become labels 0 to 3. The images themselves stay where they are; nothing is
copied:

```text
data/
├── images/            your JPEGs, untouched
│   ├── cat/
│   ├── dog/
│   ├── fox/
│   └── owl/
└── ds/                the dataset
    └── _forebay/
        └── v00000001.penstock   its manifest: which file holds each sample, and its label
```

`forebay.Dataset("data/ds")` opens the dataset by reading that manifest. Because the manifest only points at the
images, keep them where they were when you indexed them. If an image goes missing, its batch holds
another image in its place and counts it in `batch["failures"]`. Pass `max_failures=0` to `to_numpy` or `to_torch` to
raise an error instead.

A directory holds one dataset. Indexing into a directory that already holds one replaces it: the new manifest
becomes the dataset's next version, and jobs that open the dataset afterwards see only the new rows. Give each
dataset its own directory, such as `data/train` and `data/val`. Datasets in separate directories do not affect each
other, even when one sits inside another's folder. [Versions](../concepts/manifest.md#versions-how-a-manifest-is-committed)
explains how a replaced dataset's earlier versions are kept and removed.

## How the batch is made

The [plan][forebay.Plan] chooses 64 rows per step in a seeded order: each sample is one row. The
[`Image`][forebay.Image] source reads the image column of each of those rows, and the transforms take a random
crop of each image, resize it to 224 × 224 pixels and can flip it horizontally. [`Normalize`][forebay.Normalize] converts the RGB channels to normalized
floating-point values. In the first batch, `images[0]` has shape `(3, 224, 224)`, `labels[0]` is its
class code, and `batch["row"][0]` identifies the source row.

Before training, [draw a batch](see-your-data.md) to see what the model receives, and
[measure the order](../guides/plan-quality.md) with `plan.quality()` to see that it is well shuffled.

## Use the batch in training

`pipe.epoch(0)` yields all four batches in the first epoch. Remove the `break` to see them.
Iterating `pipe` directly continues across epoch boundaries. Use that form when the training loop
controls the number of steps.

With PyTorch installed and an available NVIDIA GPU, select a CUDA output on the same pipeline:

```python
train = pipe.to_torch("cuda:0")
for step, batch in train.epoch(0):
    print(batch["image"].device, batch["image"].dtype)
    break
```

The two arrays are now PyTorch tensors on `cuda:0`. The [complete training loop](../examples/train.md)
uses them to train and evaluate a model. See [epochs and resume](../concepts/model.md) for step
numbering and checkpoints, or [choosing an output](outputs.md) for other array libraries.

## Validate on held-out data

A validation pass differs from training in three ways: every row once, in a fixed order, a last batch that may be
short, and a read that fails is an error, not a sample filled from another. Three arguments say so:

```python
--8<-- "snippets/first_validation.py"
```

```text
batches: 5 last: 16
every row once: True
```

`shuffle=forebay.Shuffle.NONE` reads the rows in storage order, `last=forebay.Last.PARTIAL` keeps the last 16 rows
as a short batch instead of filling it from the next epoch, and `to_numpy(max_failures=0)` (or `to_torch`) raises at
the first image that fails to decode. `val.epoch(0)` ends after the epoch, so the loop needs no step count. A
trainer that runs the evaluation loop itself (Lightning, the Transformers `Trainer`) takes
`forebay.Epochs(val, advance=False)`: every pass is the same epoch ([Trainers](../guides/trainers.md)).

