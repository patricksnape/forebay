# Read your first batch

In this example you’ll read 64 images and their labels into two NumPy arrays.
[Install Forebay](install.md) first. You won’t need a GPU.

## Prepare the images

If you have images in `data/images/<class>/*.jpg`, [skip to indexing](#index-the-images).
Otherwise, start in an empty directory and install Pillow.

```sh
python -m pip install Pillow
```

This script creates 256 colour gradients in four folders, one per class.

```python
--8<-- "snippets/make_toy_images.py"
```

## Index the images

Run the following examples in the same Python session from the directory containing `data/`.

```python
--8<-- "snippets/first_pipeline.py:index"
```

<a id="what-datads-is"></a>

`index.files` creates a [manifest](../concepts/manifest.md) in `data/ds` with one
row per image. Each row records the image path and label. `IMAGE_FOLDER` numbers
the classes in alphabetical order, so `cat` is 0, `dog` is 1, `fox` is 2 and `owl` is 3.

```text
data/
├── images/
│   ├── cat/
│   ├── dog/
│   ├── fox/
│   └── owl/
└── ds/
    └── _forebay/
        └── v00000001.penstock
```

You only need to index the images once. Leave the JPEGs where they are so Forebay
can find them later.

!!! note "Use a separate directory for each dataset"
    Indexing another set of files into `data/ds` creates a new
    [version](../concepts/manifest.md#versions-how-a-manifest-is-committed).
    Anyone opening `data/ds` will see only the new rows. Use separate directories
    for training and validation, such as `data/train` and `data/val`.

!!! warning "Give a validation set the training classes"
    Labels are numbered from the folders that are there. If the validation folder
    has no `cat`, `dog` becomes 0 there but stays 1 in training. To keep the
    numbers the same, give the validation index the training classes:

    ```python
    folders = forebay.index.Template(
        "{class}/**",
        label="class",
        classes=forebay.Dataset("data/train").classes,
    )
    forebay.index.files(
        "data/val", "data/val_images/**/*.jpg", fields_from_path=folders
    )
    ```

## Choose the samples for each step { #how-the-batch-is-made }

The [plan][forebay.Plan] chooses 64 rows for each step.

```python
--8<-- "snippets/first_pipeline.py:plan"
```

Keep the dataset and seed the same to repeat the order on your next run.

## Build the pipeline

A pipeline reads the rows in the plan and prepares them for your model.
[`Image`][forebay.Image] decodes the JPEGs and [`Fields("label")`][forebay.Fields]
reads their labels.

```python
--8<-- "snippets/first_pipeline.py:pipeline"
```

`RandomResizedCrop` crops each image at random and resizes it to 224 × 224 pixels.
`HFlip` flips some of the crops horizontally. [`Normalize`][forebay.Normalize]
uses a fixed mean and standard deviation for each RGB channel.
`to_numpy()` returns the results as NumPy arrays on the CPU.

## Read a batch

An *epoch* is one pass through the samples in the plan. The first epoch starts at
step 0. Use `break` to stop after the first batch.

If you brought your own images, the default shuffle fills a short batch with
samples from the next epoch. With fewer than 64 images, you’ll see some images
more than once in the first batch. To keep a smaller batch, set
`last=forebay.Last.PARTIAL` in the [plan](#how-the-batch-is-made).

```python
--8<-- "snippets/first_pipeline.py:batch"
```

```text
0 (64, 3, 224, 224) float32 (64,) int64
```

The first number is the step. Next come the shape and data type of each array.

- `images` has shape `(64, 3, 224, 224)`. The axes are batch, colour channel, height
  and width. For example, `images[0, 0]` is the red channel of the first image.
- `labels` has shape `(64,)`, with one integer per image.
  `dataset.classes[labels[0]]` gives you the first image’s class name.

The `batch` dictionary also tells you where each image came from.
`batch["row"][0]` is the dataset row for the first image in the batch.
[See your data](see-your-data.md) shows how to find the original file.

By default, Forebay replaces an unreadable image with another from the batch.
`batch["failures"]` counts these replacements. Use `to_numpy(max_failures=0)`
to stop at the first failure.

## Use the batch in training

Remove the `break` to read all four batches in `pipe.epoch(0)`. To keep reading
across epochs, iterate over `pipe.steps()` until you reach the step you want.

With PyTorch and an NVIDIA GPU, you can change the output of the same pipeline.

```python
train = pipe.to_torch("cuda:0")
for step, batch in train.epoch(0):
    print(batch["image"].device, batch["image"].dtype)
    break
```

```text
cuda:0 torch.float32
```

The images and labels are PyTorch tensors on `cuda:0`. The
[complete training loop](../examples/train.md) uses them to train a model.
For other array libraries, see [Where batches go](outputs.md).

## Read every validation image once { #validate-on-held-out-data }

What if the batch size doesn’t divide the number of images evenly? Try reading
the same 256 images in batches of 60. For a real evaluation, replace `data/ds`
with the directory of your held-out dataset.

```python
--8<-- "snippets/first_validation.py"
```

```text
batches: 5 last: 16
every row once: True
```

Four full batches account for 240 images. The last batch contains the remaining 16.
`shuffle=forebay.Shuffle.NONE` keeps rows in storage order and defaults to
`forebay.Last.PARTIAL`. The example sets it explicitly so the last batch stays
partial even if you turn shuffling on. With shuffling enabled and no explicit
`last`, the [default is to wrap](../concepts/model.md#epochs) into the next epoch.

`max_failures=0` makes the loop stop if any image fails to load.
If your [trainer](../guides/trainers.md) manages the loop, pass
`forebay.Epochs(val, advance=False)` to repeat the same epoch on each validation pass.

