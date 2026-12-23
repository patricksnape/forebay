# The manifest

A forebay dataset is your data where it already is, plus a **manifest**: a few Arrow tables that say, for each
sample, which file holds its bytes, at what offset and how many. Indexing writes the manifest and copies nothing.
Because the byte ranges are known up front, forebay plans its reads before it touches your data, and gets each
sample with a row lookup and one ranged read.

Here are two WebDataset tar shards indexed in place
([Getting data in](../guides/ingest.md#webdataset-shards)):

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

A **penstock** is a ZIP archive with a fixed structure. Each table in it is stored uncompressed in the ZIP, so it
is one contiguous byte range of the file: forebay memory-maps it locally, or fetches it with one ranged read
from an object store, and reads it without a copy. Its first member, `penstock`, holds the format's version, so
a penstock is recognisable even when renamed. Any ZIP tool lists it (`unzip -l`), and Python's `zipfile` reads
its tables.

The tables are zstd-compressed Feather v2
([Arrow IPC](https://arrow.apache.org/docs/format/Columnar.html#ipc-file-format) files). They are columnar
tables that any Arrow reader opens, including pyarrow, polars and DuckDB. They are not a database or Parquet:
Arrow IPC stores columns in their in-memory layout, so opening a dataset of millions of rows decompresses a
few columns and parses nothing row by row.

For why forebay keeps a manifest even for a Lance dataset, see
[Design](design.md#why-the-manifest-is-separate).

## Versions: how a manifest is committed

You can index a dataset again, or prime it, while a job reads it. The job keeps a complete manifest, and new
readers see the new one only once it is complete.

Each write (an index, a prime commit, or a table added to a version) publishes a new version:

1. The writer builds the whole penstock on local disk.
2. It claims the next version number by creating `vNNNNNNNN.claim`, only if no claim with that number exists:
   as an atomic hard link on a local disk, or as a conditional write on S3. If two writers race for a number,
   the first to claim it wins, and the other takes the next number.
3. It then moves or uploads the penstock to `vNNNNNNNN.penstock`. A rename on a local disk and a completed
   upload on S3 make the file appear whole, so a reader never sees part of a version.

A reader opens the highest-numbered penstock, so it sees the previous version or the new one, never a mix. A
claim whose penstock has not appeared yet belongs to a writer that is still uploading, or one that stopped; its
number is skipped. Numbers are never reused, so a version's file never changes under its name.
[`Dataset.manifest_path()`][forebay.Dataset.manifest_path] returns the current version's penstock.

Old versions stay until you delete them with [`Dataset.prune()`][forebay.Dataset.prune]. It keeps the newest
version, and any version whose successor was published less than a day ago (`min_age=`), since a job that opened
it may still be reading it. It also deletes what only the deleted versions used: media files and label tables
forebay wrote into the dataset (under `data/` and `labels/`), a finished prime's working files in
`_forebay/prime/`, and claims below the oldest version kept. Files indexed in place are never deleted.
`dry_run=True` lists what would go.

Kind corrections from `set_kinds` (`kinds.arrow`) and [annotation sets](../guides/annotations.md)
(`annotations/<name>/v<N>/`) are tables in the penstock too. Recording one publishes a new version, and a new
version of the dataset carries them over.

## rows.arrow: one row per sample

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

Each blob column, here `image`, is stored as up to three columns: which object holds the blob (`image_object`,
u32), at what byte offset (`image_offset`) and how many bytes (`image_len`, u32). The manifest stores them as
small as they go. The offset is u32 when every offset fits in 32 bits, and u64 otherwise. A column is left out
when its value follows from the row: files indexed in place, one per row in row order, need neither the object
(row `r` is in object `r`) nor the offset (each blob starts its file). Integer columns such as `label` are stored in
32 bits when every value fits. Every reader sees the full columns. Plans filter, weight and balance on the other columns
([Sampling and balance](sampling.md)). Here that is `label`, but it can be sizes, durations or anything you
add.

## objects.arrow: what the rows point into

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

Paths are relative to the store's root. For a local dataset, a path is the absolute path without its
leading `/`. For `s3://bucket/...`, it is the key in the bucket. If you move or copy a dataset as a whole,
for example from a local disk to S3, forebay rebases the paths under its old location onto the new one, so
the manifest still resolves.

`size` is a local file's size in bytes when it was indexed. When a file has another size as forebay opens it, the
byte ranges of its rows are no longer right, and the run stops with [`ReadFailed`][forebay.errors.ReadFailed]. Index the
dataset again after changing its files. `meta.arrow` also holds the modification times of up to 16 files, and a run warns when
one differs. Objects in a remote store have no recorded size.

## From a row to its bytes

Row 3 is object 0, bytes `[11264, 11264 + 740)`:

<div class="fb-object" markdown="0">
  <div class="fb-object-name">shard-0.tar</div>
  <div class="fb-object-bar">
    <span class="fb-seg fb-hdr" style="flex: 512"></span><span class="fb-seg" style="flex: 725">0</span><span class="fb-seg fb-gap" style="flex: 2859"></span><span class="fb-seg" style="flex: 741">1</span><span class="fb-seg fb-gap" style="flex: 2843"></span><span class="fb-seg" style="flex: 740">2</span><span class="fb-seg fb-gap" style="flex: 2844"></span><span class="fb-seg fb-hit" style="flex: 740">3</span><span class="fb-seg fb-gap" style="flex: 2844"></span><span class="fb-seg" style="flex: 740">4</span><span class="fb-seg fb-gap" style="flex: 2000"></span>
  </div>
  <div class="fb-object-legend"><span class="fb-key"></span> a row's image bytes &nbsp; <span class="fb-key fb-hit"></span> row 3: one ranged read &nbsp; <span class="fb-key fb-gap"></span> the sample's other files (<code>.cls</code>, <code>.txt</code>) and tar headers, not read</div>
</div>

Because the byte ranges are known before any read, a plan that takes rows 0 to 4 together reads one range
that covers them, not five. That is how block shuffles
([Shuffling and IO cost](shuffle.md)) turn into fewer, larger reads.

## Files in place: one object per row

The same layout covers a folder of files indexed with [`forebay.index.files`][forebay.index.files]. Every
row is then its own object, read whole from offset 0.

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

One object per row means one request per sample on an object store. [Priming](priming.md) rewrites such a
dataset into a few large objects, in the order a pipeline reads them. Its manifest then looks like the tar
shards' manifest, with many rows per object at increasing offsets.

## Grouped datasets: a location index instead of per-row locations

Per-row locations cost up to 16 bytes per row per blob column, which adds up at billions of rows. A primed
dataset, or one written with [`forebay.writer`](../reference/data.md#forebay.writer), stores its rows in
groups instead, and its manifest keeps their locations as an index that loads in parts:

| table | holds | read |
|---|---|---|
| `groups.arrow` | per group and blob column: the object holding the group's chunk and the chunk's first byte | at open |
| `index/part-NNNNN.arrow` | per row of about a million: its offset from the chunk's first byte (u32) and its length (u32) | when one of its rows is first read |
| `index/part-NNNNN.shared.arrow` | the rows whose value is stored in another chunk (a value shared with an earlier row), with their full location | with its part |
| `index.arrow` | the parts: first row and rows of each | at open |

`rows.arrow` then holds only the labels and other scalar columns.

A row's location is its group's object, at the group's first byte plus the row's offset, unless the shared table
lists the row with a location of its own. Opening the dataset loads one entry per group: 8 bytes for its first
row, plus 12 bytes per blob column (its object and base). With one blob column in groups of 64, that is about 0.3
bytes per row, instead of 16 bytes per row for each blob column. A dataset of ten billion rows therefore opens with
about 3 GB of index in memory (less on disk, where the tables are compressed), rather than 160 GB per blob
column. Each machine then loads only the parts that hold the rows it reads, one part per million rows. From S3,
a source fetches the parts its first rows need 16 at a time when it opens; for an index of up to about a billion rows
it fetches the other parts in the background, so the first steps seldom wait for an index request. A larger index
fetches each part when a row of it is first read.

## How a job reads the manifest

A job does not load the manifest into each process. The first process on a machine to open a version decompresses
its rows table (and, for a grouped dataset, each index part when it is first needed) into
`~/.cache/forebay/manifests`, once per machine, and every process then memory-maps that copy. A source looks up a
row's location and label in the mapped table when it plans or reads that row, so the processes of a multi-GPU job
share one copy through the page cache, and a process's own memory does not grow with the dataset: opening a
100-million-row image dataset added 0.05 GB to the process. The copy takes 8 to 24 bytes per row of disk and page
cache on each machine for a blob column's location and an integer label: 8 for files indexed in place (a length and
a 32-bit label), 16 for blobs packed into objects under 4 GiB, 24 when offsets need 64 bits. The kernel can drop its
pages under pressure.

Two features read a value of every row when they are built: window plans, which size their windows by every row's
bytes, and duration-budgeted batching, which needs every row's duration. They hold those values for the plan's
lifetime.

## The other tables

| table | holds |
|---|---|
| `text.arrow` | string columns that can be long or unique per row, such as `source` (the sample's key or path) and captions like the shards' `txt`; they are kept out of `rows.arrow` so planning reads only the small columns |
| `fragments.arrow` | contiguous row ranges as `fragment_id`, `first_row` and `rows`: a Lance dataset's fragments, or one range for indexed files |
| `columns.arrow` | one row per column: its name, its role (a blob, a scalar, a category or a text column) and, for a blob, its kind: `codec`, `dtype` and `shape`. A number or bool scalar's `dtype` is the one it was written with, which `rows.arrow` may store narrower. A category is a string column declared one, such as a path template's field or a `writer.Category` column. A text column is a string column declared text (`writer.Text`) or one with more than half its values distinct |
| `meta.arrow` | one row: the format version, the dataset's URI and version, the row count and the tool that built it |

A blob's kind says how its source decodes it: here, JPEG (the last line of the output below). Tensors
carry a `dtype` and a `shape`. What a column is, such as a mask or a point set that follows an image, is not
recorded here: the pipeline's sources declare it (`role=`, `belongs_to=`).

## Reading it yourself

The penstock is a plain ZIP of plain Arrow tables, with no private parts. This reads row 3's bytes by hand, with
Python's `zipfile` and pyarrow:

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
