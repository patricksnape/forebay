# See your data

To check the random crops and flips, compare the first six images in a batch
with the [originals](first-pipeline.md#index-the-images). Each red box in the
top row marks the crop shown directly below it.

![Six toy images in two rows: the source files with a red crop box, and the crops the model receives](../assets/see_data.png)

## Draw the first batch

Run this script from the directory containing `data/` to create `batch.png`.
You’ll need Pillow (`python -m pip install Pillow`). This time the crops are
160 × 160 pixels and `ColorJitter` varies their brightness and contrast.

```python
--8<-- "snippets/see_data.py"
```

```text
row 243 owl/051.jpg flipped: False
row 133 fox/005.jpg flipped: False
row 160 fox/032.jpg flipped: False
row  91 dog/027.jpg flipped: True
row 114 dog/050.jpg flipped: False
row  11 cat/011.jpg flipped: False
```

Notice how the gradient reverses direction in the fourth column. The corresponding
line for `dog/027.jpg` ends with `flipped: True`.

## Trace a sample back to its file

`pipe.batch_at(0)` reproduces step 0 without advancing the training loop.
Change the step number to inspect another batch.

- `batch["row"][i]` identifies the dataset row for image `i`. Use `files[row]` to
  find the original file or `ds[row]` to read its record.
- `batch["crop"][i]` gives the crop’s top left corner, width and height in pixels
  as `(x, y, width, height)`. `batch["flip"][i]` tells you whether the pipeline
  flipped the crop horizontally.

The script reverses `Normalize` so that Pillow can display the colours. If you use
PyTorch, call `.cpu().numpy()` on the tensor before drawing it.

To follow a particular image through training, use `pipe.positions_of(row)` to find
its positions and `pipe.item_at(position)` to inspect each occurrence. To check how
well the plan shuffles the whole dataset, see [Can you trust the order?](../guides/plan-quality.md).
