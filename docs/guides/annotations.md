# Annotations

Annotations are the attributes you sample over: a split, a quality score, the objects in an image, the
subject of a video, or time ranges inside a video. They are stored in the dataset's
[manifest](../concepts/manifest.md), as versioned *sets* keyed on a stable row key. They feed the plan's
`where=`, `weights=`, `rule=` and `units=` arguments, the [`forebay.Fields`][forebay.Fields] source (which
puts attributes in the batch) and `.map` stages. The dataset's files are never touched. You can annotate a
dataset on read-only storage by indexing a copy of the manifest, and re-annotate as often as you like.

Committing a set publishes a new version of the manifest that holds it, under `annotations/<name>/v<N>/`, in the
order of the dataset's rows. Indexing the dataset again carries every set over: a set whose rows are unchanged
stays as it is, and one whose rows were added or reordered re-joins by its row key when it is loaded.

A dataset has attributes before any annotation: its own scalar columns, such as `label`, `class`,
`width`, `height` and a table's non-file columns. Annotations add to these, and a set's column overrides
a dataset column of the same name.

Annotation sets are Arrow files beside the dataset, and writing or reading them needs no extra
dependencies. Reading a `.parquet` table into `from_table` needs `pyarrow`.

To select rows with SQL, extract their identifiers from the returned records:

```python
matches = ds.sql("SELECT _row FROM labels WHERE label = ?", 1)
plan = forebay.Plan(ds, rows=[record["_row"] for record in matches])
```

`rows` selects membership. Duplicate identifiers select the row once. To prescribe the order in
which rows appear, use [`Order`][forebay.Order].

## Annotate, commit, load

```python
--8<-- "snippets/annotations_where.py:annotate"
```

[`forebay.annotations.annotate(ds, name)`][forebay.annotations.annotate] starts a new version of the set `name`. You add columns
with the `from_*` methods and `derive`, and each is aligned to the dataset's rows as it is added. Nothing
is written until `commit()`, which writes `v1`, then `v2`, and so on. Each column declares its kind:

| Kind | Holds | Stored as | `where` | Weights |
|---|---|---|---|---|
| [`forebay.annotations.Category()`][forebay.annotations.Category] | discrete values (strings or ints) | int codes + names | `split == 'train'`, `animal in ['cat', 'dog']` | `Balance`, `Mixture`, `RepeatFactor`, `Homogeneous` / `Distinct` / `PerBatch` rules |
| [`forebay.annotations.Numeric()`][forebay.annotations.Numeric] | numbers; NaN is missing | `float64` | `quality > 0.3`, `abs(x) < 2`, `isnan(x)` | `Weight` (NaN counts 0) |
| [`forebay.annotations.Tags(sep=",")`][forebay.annotations.Tags] | several categories per row (a list, or a separator-joined string) | list of codes | `'car' in objects` | `Balance` (rarest tag, or `Multi.SUM`), `RepeatFactor` |

The columns come from these methods:

| Method | For |
|---|---|
| `from_paths(regex)` | the named groups of a regex searched in each row key (a path), such as `/(?P<subject>\d+)/(?P<take>\w+)\.mp4`. Columns are `Category` unless `kinds=` says otherwise; a row with no match gets `None` |
| `from_table(table, on=, columns=)` | a CSV, Parquet or Arrow path, a pyarrow Table, a pandas DataFrame or a dict of lists, joined to rows by the key column `on`. `match=forebay.options.Match.BASENAME` compares file names only. Rows that match nothing are counted and printed. With `columns=None` every other column is taken, as `Category` for strings and `Numeric` for numbers |
| `from_table(..., start=, end=)` | a table whose rows are *spans* in seconds, several per row, each with its own attributes (see [spans](#spans-for-video)) |
| `from_table(..., box=)` | a table whose rows are *regions* of an image, several per row, each a box in four columns `<box>_x0` .. `<box>_y1` (see [regions](#regions-of-images)) |
| `from_coco(path)` | a COCO instances JSON, giving `objects` (`Tags`: the category names present) and `n_objects` (`Numeric`), matched by file name |
| `from_label_studio(path)` | a Label Studio JSON export, whose choices become `Category` (`Tags` when there are several) |
| `from_cvat_video(path, file, fps)` | a CVAT video annotation, giving time intervals |
| `derive(name, fn)` | a column computed from the attributes known so far (this set's and the dataset's committed sets) |

```text
annotations/meta/v1
{'meta': [1]}
{'animal': 'category', 'height': 'numeric', 'objects': 'tags', 'quality': 'numeric', 'split': 'category', 'tier': 'category', 'width': 'numeric'}
animal: ['cat', 'dog', 'fox', 'owl'] | objects: ['car', 'dog', 'person', 'tree']
row 0: cat train 0.27 ['person']
```

[`forebay.annotations.list_annotations(ds)`][forebay.annotations.list_annotations] lists the committed sets and their versions. The
current manifest version holds the newest version of each set; older versions stay in the manifest versions
that held them, until those are deleted.
[`forebay.attributes(ds)`][forebay.attributes] loads the latest version of every set, or a pinned version
such as `sets={"meta": 1}`. It returns numpy arrays in row order, with their kinds and category names.
`a["split"]` is an `int32` array of codes, `a.names["split"]` holds the names, and `a.label("split", code)`
gives one name. A `Tags` attribute is an object array that holds each row's code array.
[`plan.attributes()`][forebay.Plan.attributes] gives the attributes of what a plan samples: the rows, or one
value per span or window for clips of a set's spans or a grid's windows.

A dataset's own columns appear there too. Integer `label` and `class` columns are categories, and so are a path
template's string fields, [`writer.Category`][forebay.writer.Category] columns, and other string columns with at
most half their values distinct. Other numbers and bools are
numeric. Blob columns and unique keys such as paths are skipped.

The row key is the `source` column (a path, for `forebay.index.files`), else `id`, or the key you give to
`annotate(key=)`. A set records the dataset's version and a fingerprint of its keys in row order, and
loading checks both. A set made for an older version of the dataset still loads when every key is found,
because it is re-joined by key. Loading fails loudly when keys are missing, or when two sets define the
same attribute. `http(s)://` datasets are read-only and refuse annotation.

## Sampling over attributes

Everything below compiles to per-row arrays that the deterministic planner uses. It costs no IO at run
time and stays exactly resumable ([Sampling and balance](../concepts/sampling.md)).

```python
--8<-- "snippets/annotations_where.py:sample"
```

```text
where only:      {'cat': 738, 'dog': 811, 'fox': 786, 'owl': 225}
+ Balance:       {'cat': 642, 'dog': 637, 'fox': 637, 'owl': 644}
Mixture 50% owl: {'cat': 405, 'dog': 446, 'fox': 429, 'owl': 1280}
```

The counts are uses over 40 steps of 64. Each plan argument does the following:

| Argument | Over | Does |
|---|---|---|
| `where=` | any attribute | an expression with comparisons, `and` / `or` / `not`, `in`, arithmetic, `abs()` and `isnan()`. Categories compare by name (`split == 'train'`) or code, as in `x in ['a', 'b']`; on tags, `'car' in objects`. A missing number (NaN) fails every comparison but `!=` |
| `rows=` | | row numbers, a column mapping, or an Arrow table with a `_row` column. Combined with `where`. |
| `weights=` | any attribute | a sequence of per-row weights, or terms that multiply: `Balance(attr, alpha)`, `Mixture(attr, proportion= / repeat= / count=)`, `RepeatFactor(attr, thresh)`, `Weight(attr)` |
| `rule=` | any attribute (window plans) | `Distinct(attr)`: one row per value in a batch; `Homogeneous(attr)`: one value per batch; `PerBatch(attr, k=)`: `batch / k` values with `k` rows each |
| `units=` | span sets (video), region sets (images) | `Clips(within=set)`, `Clips(within=set, tile=Tile(seconds, stride))`, `Rows(within=set, crop="box")` |
| `epoch_size=` | | uses per epoch; by default fixed by count or repeat terms, otherwise the rows that pass `where` |

The terms are explicit. `Balance(attr, alpha=0)` gives every group an equal share, `alpha=1` keeps the
stored shares, and `0.5` is temperature sampling. A `Mixture` proportion redistributes uses, while its
repeat and count options fix the uses per epoch. Terms multiply, so `Balance` times `Mixture` is a
product of per-row factors, not a sequence; balancing and then mixing in 50% owls does not give 50% owls.
The reference pages are [`forebay.Balance`][forebay.Balance], [`forebay.Mixture`][forebay.Mixture],
[`forebay.RepeatFactor`][forebay.RepeatFactor], [`forebay.Weight`][forebay.Weight],
[`forebay.Distinct`][forebay.Distinct], [`forebay.Homogeneous`][forebay.Homogeneous] and
[`forebay.PerBatch`][forebay.PerBatch].

Oversampling is not free. Without a window plan, a row used three times in an epoch is read three times.
The examples above warn about this and suppress the warning. A window plan with reuse,
`Plan(window=forebay.StorageWindow(reuse=...))`, lets one read serve several uses
([Shuffling and IO cost](../concepts/shuffle.md)).

```python
--8<-- "snippets/annotations_where.py:tags"
```

```text
None                                    256 items per epoch
'car' in objects                        104 items per epoch
'car' in objects and quality > 0.5       64 items per epoch
```

## Attributes in the batch

`forebay.Fields(*names)` adds attributes to each batch; the `animal` codes counted above come from it.
`batch[name]` holds one value per sample, in plan order. Category codes are `int64`, an annotation's numbers are
`float64`, and a dataset's own number and bool columns keep the dtype they were written with. Codes number the sorted values (numbers in numeric order, then text), so they are the same
whatever order the rows are in. In a `.map` stage, `forebay.attributes(ds)` is the full table, indexed by `batch["row"]`. Side
tables keyed by the *original* row of a primed dataset are indexed through
[`forebay.source_rows(pipe)`][forebay.source_rows].

A pipeline of fields alone, such as `forebay.Pipeline(plan, forebay.Fields("price", "label"))`, reads no blob: its batches
are the planned rows' values with their `row`, `position` and `epoch`.

## Spans for video

A span set holds time ranges in seconds per video, each with its own attributes, such as scenes,
actions or captions with timestamps. Pass start and end columns to `from_table(start=, end=)`, and the
table's rows become spans. With `Plan(units=forebay.Clips(within=set))`, an epoch is made of the
spans. Each sample has its video's attributes plus the span's columns (and `seconds`), so `where`,
weights and rules apply per span, and the plan draws each clip inside its span. A span with four box columns
(`box_x0`, `box_y0`, `box_x1`, `box_y1`) crops its clips with `Clips(within=set, crop="box")`.

```python
--8<-- "snippets/annotations_intervals.py"
```

```text
8 units per epoch (8 videos x 2 intervals, half pass)
(4, 8, 3, 64, 64) starts (s): [0.31, 0.88, 0.0, 1.19]
```

`forebay.Clips(within=set, tile=forebay.Tile(seconds, stride=stride))` cuts fixed windows over each span, and
`forebay.Clips(tile=forebay.Tile(seconds, stride=stride))` over each whole video. See [Video](video.md).

## Regions of images

A region set holds boxes per row, such as the faces in a photo. Pass the box to `from_table(box="box")`, with the
table's columns `box_x0`, `box_y0`, `box_x1`, `box_y1` in source pixels. With
`Plan(units=forebay.Rows(within=set, crop="box"))`, an epoch is made of the regions: each sample is one region,
with its row's attributes, and a `forebay.Image` source decodes only the box.

## Limits

- Annotations are per row, per span or per region. Per-object annotations such as boxes and instance masks are
  not attributes. They ride along in a side table indexed by `batch["row"]` and a `.map` stage, as
  [`zoo/detection_lvis`](../examples/detection_lvis.md) and `detection_yolo` do.
- A set is bound to row keys, so the keys must be unique, and `annotate` raises on duplicates. Two sets
  cannot define the same attribute.
- Sets are files in the dataset's store, so annotating an `s3://` dataset writes there. `http(s)://` is
  read-only.
- Everything is loaded into host memory as arrays, with one entry per row. This is fine for millions of
  rows, but it is not designed for per-row strings of unbounded size; captions go through
  [`forebay.Text`](text.md).
