# See your data

Look at a batch before you train on it. This script draws six samples of the first training batch: above, each
source file with the crop that was taken from it, and below, the image the model receives.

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

![Six toy images in two rows: the source files with a red crop box, and the crops the model receives](../assets/see_data.png)

- `pipe.batch_at(step)` makes the batch of any step, with the same samples and the same random draws as training.
  To follow one image instead, `pipe.positions_of(row)` says where a row is delivered and `pipe.item_at(position)`
  makes that sample.
- `batch["row"]` is each sample's row of the dataset, and `forebay.row_keys(ds)` maps a row to its file. `ds[row]` is
  the row's record.
- `batch["crop"]` is the box `(x, y, width, height)` in source pixels, and `batch["flip"]` says whether the sample was
  mirrored.
- `Normalize` leaves values the eye cannot read, so the script undoes it.

With `to_torch`, call `.cpu().numpy()` on a tensor before drawing it.

Next, check that the samples come in a good order: [Can you trust the order?](../guides/plan-quality.md)
