# The manifest

How can Forebay tell you which labels occur in a batch without opening a single
JPEG? When you index your files, Forebay writes a *manifest*. It records where
to find each row’s data and stores small values such as labels alongside those
locations. The [plan](model.md) can use these values to select rows before
the pipeline reads the images.

## A folder of images { #files-in-place-one-object-per-row }

Start with the folder you indexed in [Read your first batch](../getting-started/first-pipeline.md).
Each JPEG occupies a whole file. You can find it using two tables.
`rows.arrow` gives the file number, byte offset, length and label.
`objects.arrow` gives the path for each file number.

<div class="fb-sheet" markdown="0">
<table>
<caption>rows.arrow of an ImageFolder tree (256 rows; the first 3)</caption>
<thead><tr><th class="fb-rownum">row</th><th class="fb-loc">image.object</th><th class="fb-loc">image.offset</th><th class="fb-loc">image.len</th><th>label</th><th>class</th></tr></thead>
<tbody>
<tr><td class="fb-rownum">0</td><td>0</td><td>0</td><td>7473</td><td>0</td><td>cat</td></tr>
<tr><td class="fb-rownum">1</td><td>1</td><td>0</td><td>4766</td><td>0</td><td>cat</td></tr>
<tr><td class="fb-rownum">2</td><td>2</td><td>0</td><td>3661</td><td>0</td><td>cat</td></tr>
</tbody>
</table>
</div>

<div class="fb-sheet" markdown="0">
<table>
<caption>its objects.arrow</caption>
<thead><tr><th class="fb-rownum">object</th><th>path</th><th>size</th></tr></thead>
<tbody>
<tr><td class="fb-rownum">0</td><td>home/me/project/data/images/cat/000.jpg</td><td>7473</td></tr>
<tr><td class="fb-rownum">1</td><td>home/me/project/data/images/cat/001.jpg</td><td>4766</td></tr>
<tr><td class="fb-rownum">2</td><td>home/me/project/data/images/cat/002.jpg</td><td>3661</td></tr>
</tbody>
</table>
</div>

For example, row 1 points to object 1, which is `cat/001.jpg`.
The image starts at byte 0 and occupies all 4,766 bytes of the file.
The planner can read the label, 0, from the first table alone.

## Images in a tar archive

Suppose you store several images in the same file, as in a
[WebDataset shard](../guides/ingest.md#webdataset-shards). The tables work
the same way. Several rows can point to one object, each at a different offset.

### Image locations in `rows.arrow` { #rowsarrow-one-row-per-sample }

<div class="fb-sheet" markdown="0">
<table>
<caption>rows.arrow (16 rows; the first 5)</caption>
<thead><tr><th class="fb-rownum">row</th><th class="fb-loc">image.object</th><th class="fb-loc">image.offset</th><th class="fb-loc">image.len</th><th>label</th></tr></thead>
<tbody>
<tr><td class="fb-rownum">0</td><td>0</td><td>512</td><td>725</td><td>0</td></tr>
<tr><td class="fb-rownum">1</td><td>0</td><td>4096</td><td>741</td><td>1</td></tr>
<tr><td class="fb-rownum">2</td><td>0</td><td>7680</td><td>740</td><td>0</td></tr>
<tr><td class="fb-rownum">3</td><td>0</td><td>11264</td><td>740</td><td>1</td></tr>
<tr><td class="fb-rownum">4</td><td>0</td><td>14848</td><td>740</td><td>0</td></tr>
<tr><td class="fb-rownum">…</td><td>…</td><td>…</td><td>…</td><td>…</td></tr>
</tbody>
</table>
</div>

The object number, offset and length locate each image. The last column
holds the label. A plan can also [filter or balance samples](sampling.md)
by size, duration or other attributes.

The table shows the values a reader sees. Forebay can omit columns that it
can reconstruct. In the folder example the object number always equals the
row number and the offset is always zero, so neither column needs storage.
Object numbers and lengths use 32 bits. Offsets and integer fields such as
`label` use 32 bits when the values fit and 64 bits otherwise.

### File paths in `objects.arrow` { #objectsarrow-what-the-rows-point-into }

<div class="fb-sheet" markdown="0">
<table>
<caption>objects.arrow</caption>
<thead><tr><th class="fb-rownum">object</th><th>path</th><th>size</th></tr></thead>
<tbody>
<tr><td class="fb-rownum">0</td><td>home/me/project/data/ing_shards/shard-0.tar</td><td>30720</td></tr>
<tr><td class="fb-rownum">1</td><td>home/me/project/data/ing_shards/shard-1.tar</td><td>30720</td></tr>
</tbody>
</table>
</div>

Each path is relative to the root of its store. A local path omits the
leading `/`. An S3 path is the key within the bucket. If you move the dataset
as a whole, Forebay resolves paths under its original directory relative to
the new location.

For local files, `size` records the byte count at indexing time. If a file
changes size, its offsets may be wrong. Forebay raises
[`ReadFailed`][forebay.errors.ReadFailed] when it detects the change.
Reindex after editing your files. Forebay also checks modification times
for up to 16 files and warns if they change. Remote objects have no recorded
size in this table.

### From a row to its bytes

Look up row 3 in `rows.arrow`. It points to object 0, which `objects.arrow`
identifies as `shard-0.tar`. Forebay can read the 740 bytes starting at
offset 11,264 without scanning the preceding entries.

<div class="fb-object" markdown="0">
  <div class="fb-object-name">shard-0.tar</div>
  <div class="fb-object-bar">
    <span class="fb-seg fb-hdr" style="flex: 512"></span><span class="fb-seg" style="flex: 725">0</span><span class="fb-seg fb-gap" style="flex: 2859"></span><span class="fb-seg" style="flex: 741">1</span><span class="fb-seg fb-gap" style="flex: 2843"></span><span class="fb-seg" style="flex: 740">2</span><span class="fb-seg fb-gap" style="flex: 2844"></span><span class="fb-seg fb-hit" style="flex: 740">3</span><span class="fb-seg fb-gap" style="flex: 2844"></span><span class="fb-seg" style="flex: 740">4</span><span class="fb-seg fb-gap" style="flex: 2000"></span>
  </div>
  <div class="fb-object-legend"><span class="fb-key"></span> a row's image bytes &nbsp; <span class="fb-key fb-hit"></span> row 3: one ranged read &nbsp; <span class="fb-key fb-gap"></span> the sample's other files (<code>.cls</code>, <code>.txt</code>) and tar headers, not read</div>
</div>

If a batch includes rows 0 to 4, Forebay can read one range covering all five
images, including the gaps. The same optimisation wouldn’t help with five
separate JPEG files. [Shuffling and IO cost](shuffle.md) shows how the order
of the samples affects the number of reads.

## Inside the manifest

Here’s the directory layout for the two shards. The `.arrow` entries are
members of one file, `v00000001.penstock`.

```text
data/ing_shards/
├── shard-0.tar                 your data, untouched
├── shard-1.tar
└── _forebay/
    ├── v00000001.penstock      the manifest: version 1, one file
    │   ├── rows.arrow              one row per sample: where its bytes are, its labels
    │   ├── objects.arrow           the files (objects) the rows point into
    │   ├── text.arrow              long strings: keys, captions, source paths
    │   ├── fragments.arrow         row ranges, for planning
    │   ├── columns.arrow           which columns are blobs, labels or text, and what the blobs are
    │   └── meta.arrow              the dataset's URI and version, its row count and the tool that built it
    └── v00000001.claim         the writer's claim on version number 1
```

A `.penstock` file is a ZIP archive. Its first member, `penstock`, identifies
the format version. You can list the members with `unzip -l` or read them with
Python’s `zipfile` module.

The tables use Feather v2 ([Arrow IPC](https://arrow.apache.org/docs/format/Columnar.html#ipc-file-format))
with Zstandard compression. The ZIP archive stores each table as a contiguous
range of bytes without compressing it again. Forebay can fetch a single table
from an object store in one request. You can open the tables with PyArrow,
Polars or DuckDB.

For the reasons Forebay keeps this index even when the underlying format has
one of its own, see [Why the manifest is separate](design.md#why-the-manifest-is-separate).

## How the index scales to billions of rows { #grouped-datasets-a-location-index-instead-of-per-row-locations }

A location can take up to 16 bytes per row for each column of binary data.
At ten billion rows that’s 160 GB for a single image column. To avoid loading
all those locations at startup, [priming](priming.md) and
[`forebay.writer`](../reference/data.md#forebay.writer) group rows together.

Each group records a file and a starting offset for each binary column.
A row’s own offset is relative to that starting point. Forebay loads the
group locations when it opens the dataset and can fetch the individual
offsets as it needs them.

| Table | Contents | When Forebay reads it |
|---|---|---|
| `groups.arrow` | The object and starting byte of each group’s columns | At startup |
| `index.arrow` | The first row and row count of each index part | At startup |
| `index/part-NNNNN.arrow` | A 32-bit offset and length for each row in a part of about a million rows | When a row in the part is needed |
| `index/part-NNNNN.shared.arrow` | Full locations for values shared with earlier groups | With the corresponding part |

`rows.arrow` holds the labels and other scalar columns. If a value is shared,
the location in the shared table takes precedence.

Each group needs 8 bytes for its first row and 12 bytes per binary column.
For one column in groups of 64, the group index takes about 0.3 bytes per row,
or roughly 3 GB for ten billion rows.

On S3, Forebay fetches the parts needed for the first rows up to 16 at a time.
For datasets of up to about a billion rows, it fetches the remaining parts in
the background. For larger datasets it loads each part on demand.

## How a job reads the manifest

The first process to open a manifest version on a machine decompresses the
rows table into `~/.cache/forebay/manifests`. Other processes on the machine
memory-map the same copy. In a multi-GPU job the processes share the cached
pages, and the operating system can reclaim them under memory pressure.
Grouped indexes use the same cache for each part.

For a binary column and an integer label, the local copy typically needs
8 bytes per row for individual files, 16 for packed objects under 4 GiB
and 24 when offsets require 64 bits.

Two kinds of plans need a value from every row at startup. [Window plans](shuffle.md#window-plans)
use row sizes to fill their windows. [Audio budgets](sampling.md#budget-batching)
use clip durations to form batches. The plan keeps these values for its lifetime.

## Versions: how a manifest is committed

You can reindex a dataset while a training job reads it. The job keeps
its version of the manifest. New readers see the latest complete version.

1. The writer builds the archive locally.
2. It claims the next version number by creating `vNNNNNNNN.claim` with an
   atomic hard link on disk or a conditional write on S3. If another writer
   already claimed the number, it tries the next one.
3. It publishes `vNNNNNNNN.penstock` with a local rename or a completed upload.

Readers open the highest-numbered complete archive. They ignore claims
without a matching archive, including claims left by interrupted writes.
Version numbers are never reused. [`Dataset.manifest_path()`][forebay.Dataset.manifest_path]
returns the path to the current archive.

Adding [annotations](../guides/annotations.md) or correcting types with
`set_kinds` also publishes a version. Later versions carry these tables forward.

### Removing old versions

[`Dataset.prune()`][forebay.Dataset.prune] keeps the latest version and, by
default, versions superseded less than a day ago. Set `min_age` long enough
to cover jobs still reading earlier versions. Use `dry_run=True` to preview
what Forebay would remove.

Pruning removes old manifests and any media or label tables Forebay wrote
that only those versions use. It also cleans up completed priming jobs’
working files and claims below the oldest retained version. Files you indexed
in place are always preserved.

## The other tables

| Table | Contents |
|---|---|
| `text.arrow` | Long or unique strings such as file paths and captions. Keeping them separate lets the planner read only the small columns. |
| `fragments.arrow` | Contiguous ranges of rows, identified by `fragment_id`, `first_row` and `rows`. Lance datasets retain their fragments. Indexed files form one range. |
| `columns.arrow` | Each column’s name and role. For binary data it also records the codec, data type and shape. |
| `meta.arrow` | The format version, dataset URI and version, row count and tool that built the manifest. |

`columns.arrow` preserves the original numeric and Boolean types even when
`rows.arrow` uses a narrower representation. A string column can be a category,
such as a class name from a path template or a `writer.Category` column. Forebay
stores strings as text if you use `writer.Text` or if more than half of the
values are distinct and you haven’t declared a category.

The codec tells a source how to decode a value. The source defines how to use
it. For example, `role=` and `belongs_to=` tell the pipeline to apply the same
geometric transforms to a mask and its image.

## Reading it yourself

After running the [WebDataset example](../guides/ingest.md#webdataset-shards),
you can trace row 3 to its bytes with Python’s `zipfile` module and PyArrow.
The script checks that the range starts with a JPEG header.

```python
--8<-- "snippets/manifest_read.py"
```

```text
--8<-- "snippets/output/manifest_read.txt"
```

## Who writes manifests

| how the data arrives | writes the manifest |
|---|---|
| files (a glob, a list, a table of paths) | [`forebay.index.files`][forebay.index.files], [`forebay.index.table`][forebay.index.table] |
| WebDataset tar / zip shards | [`forebay.index.shards`][forebay.index.shards] |
| TFRecords, JSONL / text | [`forebay.index.tfrecord`][forebay.index.tfrecord], [`forebay.index.lines`][forebay.index.lines] |
| a Lance dataset | [`forebay.index.lance`][forebay.index.lance] (needs pylance) |
| columns in memory, or media re-encoded on the way in | [`forebay.writer`](../reference/data.md#forebay.writer) and the functions of `forebay.ingest` |
| a primed dataset | [`forebay.prime`][forebay.prime], [`forebay.priming.prime_for`][forebay.priming.prime_for] |

[Getting data in](../guides/ingest.md) has each in detail.
