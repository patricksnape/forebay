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

[`index.files`][forebay.index.files] writes a manifest that points to the original JPEGs. Each row
gets its class from the parent directory. To inspect the current manifest, use
[`dataset.manifest_dir()`][forebay.Dataset.manifest_dir].

The [plan][forebay.Plan] chooses 64 rows per step in a seeded order. The
[image lane][forebay.Pipeline.image] takes a random crop of each image, resizes it to 224 × 224 pixels
and can flip it horizontally. [`Normalize`][forebay.Normalize] converts the RGB channels to normalized
floating-point values. In the first batch, `images[0]` has shape `(3, 224, 224)`, `labels[0]` is its
class code, and `batch["row"][0]` identifies the source row.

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
