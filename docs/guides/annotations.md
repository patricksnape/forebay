# Annotations

Suppose you have a folder of images and a CSV file that says which images
belong in the training set. You can join the table to the images by file
path, then use `where="split == 'train'"` to select the training rows.
You can change the split later without moving any files.

If your dataset already has a `split` column, you can [filter on it directly](#sampling-over-attributes). An annotation set lets you add columns
after indexing.

## Annotate, commit, load

Start with the [256 example images](../getting-started/first-pipeline.md#prepare-the-images).
Run this setup once. It indexes the images in `data/ann_ds` and creates a
CSV file with a split, a quality score and a few example tags for each path.

```python
--8<-- "snippets/annotations_where.py:setup"
```

Create a set called `meta`. The folder name gives the animal, the CSV file
supplies three more columns and `derive` assigns a tier based on the score.
`commit()` saves the set in a new version of the [manifest](../concepts/manifest.md).

```python
--8<-- "snippets/annotations_where.py:annotate"
```

Check that the first image has the attributes you expect.

```python
--8<-- "snippets/annotations_where.py:load"
```

```text
{'meta': [1]}
animal: ['cat', 'dog', 'fox', 'owl'] | objects: ['car', 'dog', 'person', 'tree']
row 0: cat train 0.27 ['person']
```

The first line shows that `meta` has one version. The last line describes
the first image, a cat in the training set with a score of 0.27 and one tag.

[`forebay.attributes(ds)`][forebay.attributes] returns NumPy arrays in dataset
order. Choose the column type according to how you want to use it.

| Column type | Example | How to read it |
|---|---|---|
| [`Category`][forebay.annotations.Category] | One animal per image | `a["animal"]` holds integer codes. Look up a code in `a.names["animal"]` or use `a.label`. |
| [`Numeric`][forebay.annotations.Numeric] | A quality score | Values are `float64`. Use `isnan(quality)` in a filter to find missing scores. |
| [`Tags`][forebay.annotations.Tags] | Several objects in an image | Each row holds an array of codes. Supply lists or separate the names with commas. |

## Sampling over attributes

### Select images by tag

Use `where` to choose which rows belong in the plan. To count them without
reading any images, call `plan.samples(0)`.

```python
--8<-- "snippets/annotations_where.py:tags"
```

```text
None                                   256 samples
'car' in objects                       104 samples
'car' in objects and quality > 0.5      62 samples
```

Of the 104 images tagged `car`, 62 have a score above 0.5. Why does the
last plan still take eight steps of eight images? With the default
[epoch boundary](../concepts/model.md#epochs), the last batch takes two
images from the next epoch.

You can also select rows with [SQL](../reference/sql.md). The `labels` table
includes the annotations. Pass the matching row numbers to `rows=`.

```python
--8<-- "snippets/annotations_where.py:sql"
```

```text
64 owls
```

`rows` selects each row once, even if a query returns it more than once.
You can combine it with `where`. To specify the order, use [`forebay.Order`][forebay.Order].

### Change how often an image appears

Suppose you keep all the training images except owls with a score of 0.8 or
less. That leaves relatively few owls. Compare three ways of sampling the
remaining images over 40 batches of 64. A pipeline with only a
[`Fields`][forebay.Fields] source can count the animals without decoding the images.

```python
--8<-- "snippets/annotations_where.py:sample"
```

```text
where only:      {'cat': 738, 'dog': 811, 'fox': 786, 'owl': 225}
+ Balance:       {'cat': 642, 'dog': 637, 'fox': 637, 'owl': 644}
Mixture 50% owl: {'cat': 405, 'dog': 446, 'fox': 429, 'owl': 1280}
```

The filter alone gives 225 owls in 2,560 draws. [`Balance`][forebay.Balance]
gives each animal about a quarter of the draws. [`Mixture`][forebay.Mixture]
assigns half to owls. These counts include repeated images.

Forebay warns about the extra reads that repeated samples can incur.
A [storage window](../concepts/shuffle.md#window-plans) with `reuse` can
let several draws share one read.

<details markdown="1">
<summary>Choose weights and batch rules</summary>

- `Balance("animal", alpha=0)` gives each group an equal share. Use `alpha=1`
  to keep the original proportions or `alpha=0.5` for an intermediate mix.
  For tags, `Balance` uses the rarest tag by default. `Multi.SUM` combines the weights.
- `Mixture` accepts proportions, counts or repeat factors. You can also use
  [`RepeatFactor`][forebay.RepeatFactor] for rare classes or
  [`Weight`][forebay.Weight] for a numeric column. Missing numeric weights count as zero.
- Forebay multiplies weights for each row. Combining `Balance` with the
  mixture above can change the final share of owls. Use `epoch_size` to
  specify the number of draws in an epoch.
- With a window plan, choose [`Distinct`][forebay.Distinct] for different
  values within a batch, [`Homogeneous`][forebay.Homogeneous] for one shared
  value or [`PerBatch`][forebay.PerBatch] for `k` samples per value.

See [Sampling and balance](../concepts/sampling.md) for worked examples.

</details>

## Attributes in the batch

Add `forebay.Fields("animal", "quality")` beside `forebay.Image()` to get
both attributes in the same order as the images. Category codes in the batch
are `int64`. Numeric annotations are `float64`. Numeric and boolean columns
from the dataset keep their original types.

In a `.map` stage, use `batch["row"]` to look up values in a separate table.
For a table in the original row order of a [primed dataset](../concepts/priming.md),
use [`forebay.source_rows(pipe)`][forebay.source_rows].

## Spans for video

A video may contain several actions. To sample each action separately,
give `from_table` the start and end times in seconds. This example labels
two intervals in each of the eight [example videos](video.md#the-smallest-pipeline).
Run the video setup first.

```python
--8<-- "snippets/annotations_intervals.py:intervals"
```

For this part of the example you also need PyTorch.
With `within="actions"`, the plan applies the filter to each interval.
Only the walking interval in each video passes. Each clip starts inside
that interval and inherits the video's attributes.

```python
--8<-- "snippets/annotations_intervals.py:sample"
```

```text
8 units per epoch (8 videos x 2 intervals, half pass)
(4, 8, 3, 64, 64) starts (s): [0.31, 0.88, 0.0, 1.19]
```

The first batch contains four clips of eight frames each. The start times
are relative to the beginning of each video. To take several windows from
one interval, add [`tile=forebay.Tile(...)`](video.md#spans-and-windows-what-an-epoch-is-made-of)
to `Clips`. [`plan.attributes()`][forebay.Plan.attributes] gives you the
attributes of the units the plan samples.

## Regions of images

To sample each face in a photograph separately, give `from_table(box="box")`
one row per face. Store the corners in `box_x0`, `box_y0`, `box_x1` and
`box_y1` in source pixels. If you call the set `faces`, use
`units=forebay.Rows(within="faces")` and open the pipeline's transforms with
[`forebay.CropBox("box")`][forebay.CropBox]. Each sample is one
face with the attributes of its photograph. You can use the same four
columns on a video interval with `Clips(within="actions")`.

## Other ways to add annotations

| Where the labels come from | Method |
|---|---|
| File paths | `from_paths` uses named groups in a regular expression. Unmatched paths get missing values. |
| A CSV, Arrow or Parquet file, a table or a dictionary of lists | `from_table` joins on the column you name with `on`. Use `match=forebay.options.Match.BASENAME` if only the filenames agree. Parquet needs `pyarrow`. |
| COCO instances | `from_coco` adds object names as tags and a count per image. |
| Label Studio | `from_label_studio` reads choices as categories or tags. |
| CVAT video | `from_cvat_video` reads time intervals. |

## Limits

- Each row needs a unique key. [`annotate`][forebay.annotations.annotate]
  uses `source` or `id` by default. Use `key=` to choose another column.
  If you reindex the dataset, Forebay matches the rows by key and reports
  missing keys. Check warnings about unmatched rows when importing a table.
- Two sets cannot define the same attribute. An annotation takes precedence
  over a dataset column with the same name. To load a specific version, use
  `forebay.attributes(ds, sets={"meta": 1})` while that version is available.
- Committing a set writes Arrow files to the dataset store. For read-only
  data, keep the index in a writable location. You cannot commit to an
  HTTP or HTTPS URL.
- Attributes live in host memory. For long captions, use [Text](text.md).
  To keep all the boxes or masks for an image together, see the
  [LVIS](../examples/detection_lvis.md) and [YOLO](../examples/detection_yolo.md) examples.
