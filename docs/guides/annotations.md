# Annotations

Annotations are the attributes you sample over: a split, a quality score, the objects in an image, the
subject of a video, time ranges inside a video. They are stored beside the dataset (in
`<dataset>/_forebay/annotations/`) as versioned *sets*, keyed on a stable row key, and they feed
`Plan(where=, weights=, rule=, units=)`, [`Pipeline.fields`][forebay.Pipeline.fields] (attributes in the
batch) and `.map` stages. The dataset's files are never touched: you can annotate a dataset on read-only
storage by indexing a copy of the manifest, and re-annotate as often as you like.

A dataset already has attributes without any annotation: its own scalar columns (`label`, `class`,
`width`, `height`, a table's non-file columns). Annotations add to them, and a set's column overrides a
dataset column of the same name.

Annotation sets are Arrow files beside the dataset, written and read without extra dependencies. Reading a
`.parquet` table into `from_table` needs `pyarrow`.

## Annotate, commit, load

```python
--8<-- "snippets/annotations_where.py:annotate"
```

[`forebay.annotate(ds, name)`][forebay.annotate] starts a new version of the set `name`; columns are added with
the `from_*` methods and `derive`, aligned to the dataset's rows as they are added, and nothing is written
until `commit()`, which writes `v1`, then `v2`, ... Declare each column's kind:

| Kind | Holds | Stored as | `where` | Weights |
|---|---|---|---|---|
| [`forebay.Category()`][forebay.Category] | discrete values (strings or ints) | int codes + names | `split == 'train'`, `animal in ['cat', 'dog']` | `Balance`, `Mixture`, `RepeatFactor`, `Homogeneous` / `Distinct` / `PerBatch` rules |
| [`forebay.Numeric()`][forebay.Numeric] | numbers; NaN is missing | `float64` | `quality > 0.3`, `abs(x) < 2`, `isnan(x)` | `Weight` (NaN counts 0) |
| [`forebay.Tags(sep=",")`][forebay.Tags] | several categories per row (a list, or a separator-joined string) | list of codes | `'car' in objects` | `Balance` (rarest tag, or `Multi.SUM`), `RepeatFactor` |

Where the columns come from:

| Method | For |
|---|---|
| `from_paths(regex)` | named groups of a regex searched in each row key (a path): `/(?P<subject>\d+)/(?P<take>\w+)\.mp4`; `Category` unless `kinds=` says otherwise; no match: `None` |
| `from_table(table, on=, columns=)` | a CSV / Parquet / Arrow path, a pyarrow Table, a pandas DataFrame or a dict of lists, joined to rows by the key column `on`; `match=forebay.Match.BASENAME` compares file names only. Rows that match nothing are counted and printed. With `columns=None` every other column is taken: `Category` for strings, `Numeric` for numbers |
| `from_table(..., start=, end=)` | the table's rows are *intervals* in seconds: several per row, each with its own attributes (see [intervals](#intervals-for-video)) |
| `from_coco(path)` | a COCO instances JSON: `objects` (`Tags`: the category names present) and `n_objects` (`Numeric`), matched by file name |
| `from_label_studio(path)` | a Label Studio JSON export: choices become `Category` (`Tags` when several) |
| `from_cvat_video(path, file, fps)` | a CVAT video annotation: time intervals |
| `derive(name, fn)` | a column computed from the attributes known so far (this set's and the dataset's committed sets) |

```text
annotations/meta/v1
{'meta': [1]}
{'animal': 'category', 'objects': 'tags', 'quality': 'numeric', 'split': 'category', 'tier': 'category'}
animal: ['cat', 'dog', 'fox', 'owl'] | objects: ['car', 'dog', 'person', 'tree']
row 0: cat train 0.27 ['person']
```

[`forebay.list_annotations(ds)`][forebay.list_annotations] lists the committed sets and versions.
[`forebay.attributes(ds)`][forebay.attributes] loads the latest version of every set (or `sets={"meta": 1}`
to pin one) as numpy arrays in row order, with their kinds and category names: `a["split"]` is an `int32`
array of codes, `a.names["split"]` the names, `a.label("split", code)` one name; a `Tags` attribute is
an object array holding each row's code array. `pipe.attributes()` is the same for a pipeline's source. A
dataset's own columns appear there too: integer `label` / `class` columns and strings with repeats are
categories, other numbers are numeric, blob columns and unique keys (paths) are skipped.

The row key is the `source` column (a path for `index_files`), else `id`, or `annotate(key=)`. A set records the
dataset's version and a fingerprint of its keys in row order. Loading checks both: a set made for an older
version of the dataset still loads when every key is found (it is re-joined by key), and fails loudly when
keys are missing, or when two sets define the same attribute. `http(s)://` datasets are read-only and refuse
to annotate.

## Sampling over attributes

Everything below compiles to per-row arrays the deterministic planner uses, so it costs no IO at run time
and stays exactly resumable ([Sampling and balance](../concepts/sampling.md)).

```python
--8<-- "snippets/annotations_where.py:sample"
```

```text
where only:      {'cat': 738, 'dog': 811, 'fox': 786, 'owl': 225}
+ Balance:       {'cat': 642, 'dog': 637, 'fox': 637, 'owl': 644}
Mixture 50% owl: {'cat': 407, 'dog': 445, 'fox': 427, 'owl': 1281}
```

Counts are uses over 40 steps of 64. What each argument does:

| Argument | Over | Does |
|---|---|---|
| `where=` | any attribute | an expression: comparisons, `and` / `or` / `not`, `in`, arithmetic, `abs()`, `isnan()`. Categories compare by name (`split == 'train'`) or code; `x in ['a', 'b']`; on tags `'car' in objects` |
| `weights=` | any attribute | a sequence of per-row weights, or terms that multiply: `Balance(attr, alpha)`, `Mixture(attr, proportion= / repeat= / count=)`, `RepeatFactor(attr, thresh)`, `Weight(attr)` |
| `rule=` | any attribute (window plans) | `Distinct(attr)`: one row per value in a batch; `Homogeneous(attr)`: one value per batch; `PerBatch(attr, k=)`: `batch / k` values with `k` rows each |
| `units=` | interval sets (video) | `Intervals(set)`, `Windows(seconds, stride, within=set)` |
| `epoch_size=` | | uses per epoch; default: fixed by count / repeat terms, else the rows that pass `where` |

The terms are explicit: `Balance(attr, alpha=0)` gives every group an equal share, `alpha=1` keeps the stored
shares, `0.5` is temperature sampling. `Mixture(proportion=)` redistributes uses; `repeat=` and `count=`
fix uses per epoch. Terms multiply, so `Balance` times `Mixture` is a product of per-row factors, not a
sequence (balancing and then mixing 50% owls does not give 50% owls). Reference:
[`forebay.Balance`][forebay.Balance], [`forebay.Mixture`][forebay.Mixture], [`forebay.RepeatFactor`][forebay.RepeatFactor],
[`forebay.Weight`][forebay.Weight], [`forebay.Distinct`][forebay.Distinct], [`forebay.Homogeneous`][forebay.Homogeneous],
[`forebay.PerBatch`][forebay.PerBatch].

Oversampling is not free: a row used three times in an epoch is, without a window plan, read three times.
The examples above warn about this and suppress the warning; `Plan(window=forebay.Window(reuse=...))` lets one read
serve several uses ([Shuffling and IO cost](../concepts/shuffle.md)).

```python
--8<-- "snippets/annotations_where.py:tags"
```

```text
None                                    256 items per epoch
'car' in objects                        104 items per epoch
'car' in objects and quality > 0.5       64 items per epoch
```

## Attributes in the batch

`Pipeline.fields(*names)` adds attributes to each batch (as the `animal` codes counted above):
`batch[name]` is one value per sample, in plan order: category codes as `int64`, numbers as `float32`. In a `.map` stage `pipe.attributes()` is
the full table, indexed by `batch["row"]`; for side tables keyed by the *original* row of a baked dataset,
index through [`forebay.source_rows(pipe)`][forebay.source_rows].

## Intervals for video

An interval set holds time ranges (seconds) per video with their own attributes: scenes, actions,
captions with timestamps. Give `from_table(start=, end=)` and the table's rows become intervals. With
`Plan(units=forebay.Intervals(set))` an epoch is made of the intervals: each unit has its video's attributes
plus the interval's columns (and `seconds`), so `where`, weights and rules apply per interval, and the
video lane draws each clip inside its interval.

```python
--8<-- "snippets/annotations_intervals.py"
```

```text
8 units per epoch (8 videos x 2 intervals, half pass)
(4, 8, 3, 64, 64) starts (s): [0.34, 0.9, 0.01, 1.16]
```

`forebay.Windows(seconds, stride, within=set)` cuts fixed windows over each interval (or each whole video).
See [Video](video.md).

## Limits

- Annotations are per row (or per interval). Per-object annotations (boxes, instance masks) are not
  attributes: they ride along in a side table indexed by `batch["row"]` and a `.map` stage
  ([`zoo/detection_lvis`](../examples/detection_lvis.md) and `detection_yolo` do this).
- A set is bound to row keys, so the keys must be unique (`annotate` raises on duplicates); two sets
  cannot define the same attribute.
- Sets are files in the dataset's store: annotating an `s3://` dataset writes there; `http(s)://` is
  read-only.
- Everything is loaded into host memory as arrays (one entry per row): fine for millions of rows,
  not designed for per-row strings of unbounded size (captions go through [`Pipeline.text`](text.md)).
