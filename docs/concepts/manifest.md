# The manifest

A forebay dataset is your data where it already is, plus a **manifest**. The manifest is a directory,
`_forebay/`, of Feather v2 files with one row per sample that say where each sample's bytes are. Indexing
writes the manifest and copies nothing. Every read forebay does later is one row lookup followed by one
ranged read.

Here are two WebDataset tar shards indexed in place
([Getting data in](../guides/ingest.md#webdataset-shards)):

```text
data/ing_shards/
├── shard-0.tar            your data, untouched
├── shard-1.tar
└── _forebay/              the manifest
    ├── v00000001.arrow    the root of version 1: written last, the commit; it names the directory below
    └── v00000001-3f2a9c1e/  version 1's tables
        ├── rows.arrow         one row per sample: where its bytes are, its labels
        ├── objects.arrow      the files (objects) the rows point into
        ├── text.arrow         long strings: keys, captions, source paths
        ├── fragments.arrow    row ranges, for planning
        ├── columns.arrow      which columns are blobs, labels or text, and what the blobs are
        └── meta.arrow         the dataset's URI and version, its row count and the tool that built it
```

The `.arrow` files are zstd-compressed Feather v2
([Arrow IPC](https://arrow.apache.org/docs/format/Columnar.html#ipc-file-format) files). They are columnar
tables that any Arrow reader opens, including pyarrow, polars and DuckDB. They are neither a database nor
Parquet. Arrow IPC stores the columns in their in-memory layout, so opening a dataset of millions of rows
decompresses a few columns and parses nothing row by row.

For why forebay keeps a manifest even for a Lance dataset, see
[Design](design.md#why-the-manifest-is-separate).

## Versions: how a manifest is committed

A manifest is written again whenever a dataset is indexed again or a prime commits. Each write creates a new
version. Its tables go into a directory of the writer's own, named by the version number and a random suffix,
such as `v00000001-3f2a9c1e/`. When the tables are complete, the writer creates the version's root file,
`v00000001.arrow`, which names that directory. It creates the root only if no root with that number exists
yet: as an atomic hard link on a local disk, or as a conditional write on S3.

The root is the commit. A reader opens the highest-numbered root, so it sees either the previous version or the
new one, never a mixture of the two. If two writers race for the same number, the one that creates the root
first wins, and the other retries with the next number.
[`Dataset.manifest_dir()`][forebay.Dataset.manifest_dir] returns the current version's directory.

Old versions stay until you delete them, so a job that is still reading one is not disturbed. Kind corrections
from `set_kinds` and annotation sets are stored beside the versions in `_forebay/`, and apply to every version.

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

Each blob column, here `image`, is stored as three columns: which object holds the blob, at what byte
offset, and how many bytes long it is. Plans filter, weight and balance on the other columns
([Sampling and balance](sampling.md)). Here that is `label`, but it can be sizes, durations or anything you
add.

## objects.arrow: what the rows point into

<div class="fb-sheet" markdown="0">
<table>
<caption>objects.arrow</caption>
<thead><tr><th class="fb-rownum">object</th><th>path</th></tr></thead>
<tbody>
<tr><td class="fb-rownum">0</td><td>home/me/project/data/ing_shards/shard-0.tar</td></tr>
<tr><td class="fb-rownum">1</td><td>home/me/project/data/ing_shards/shard-1.tar</td></tr>
</tbody>
</table>
</div>

Paths are relative to the store's root. For a local dataset, a path is the absolute path without its
leading `/`. For `s3://bucket/...`, it is the key in the bucket. A dataset can be moved or copied as a
whole, and its manifest still resolves.

## From a row to its bytes

Row 3 is object 0, bytes `[11264, 11264 + 740)`:

<div class="fb-object" markdown="0">
  <div class="fb-object-name">shard-0.tar</div>
  <div class="fb-object-bar">
    <span class="fb-seg fb-hdr" style="flex: 512"></span><span class="fb-seg" style="flex: 725">0</span><span class="fb-seg fb-gap" style="flex: 2859"></span><span class="fb-seg" style="flex: 741">1</span><span class="fb-seg fb-gap" style="flex: 2843"></span><span class="fb-seg" style="flex: 740">2</span><span class="fb-seg fb-gap" style="flex: 2844"></span><span class="fb-seg fb-hit" style="flex: 740">3</span><span class="fb-seg fb-gap" style="flex: 2844"></span><span class="fb-seg" style="flex: 740">4</span><span class="fb-seg fb-gap" style="flex: 2000"></span>
  </div>
  <div class="fb-object-legend"><span class="fb-key"></span> a row's image bytes &nbsp; <span class="fb-key fb-hit"></span> row 3: one ranged read &nbsp; <span class="fb-key fb-gap"></span> the sample's other files (<code>.cls</code>, <code>.txt</code>) and tar headers, not read</div>
</div>

The rows record their byte ranges before any read, so a plan that takes rows 0 to 4 together reads one
range that covers them, not five ranges. That is how block shuffles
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
<thead><tr><th class="fb-rownum">object</th><th>path</th></tr></thead>
<tbody>
<tr><td class="fb-rownum">0</td><td>home/me/project/data/images/cat/000.jpg</td></tr>
<tr><td class="fb-rownum">1</td><td>home/me/project/data/images/cat/001.jpg</td></tr>
<tr><td class="fb-rownum">2</td><td>home/me/project/data/images/cat/002.jpg</td></tr>
</tbody>
</table>
</div>

One object per row means one request per sample on an object store. [Priming](priming.md) rewrites such a
dataset into a few large objects, in the order a pipeline reads them. Its manifest then looks like the tar
shards' manifest, with many rows per object at increasing offsets.

## Grouped datasets: a location index instead of per-row locations

A primed dataset, or one written with [`forebay.writer`](../reference/data.md#forebay.writer), stores its rows in
groups, and its manifest keeps their locations as an index rather than as three columns per row in
`rows.arrow`:

| file | holds | read |
|---|---|---|
| `groups.arrow` | per group and blob column: the object holding the group's chunk and the chunk's first byte | at open |
| `index/part-NNNNN.arrow` | per row of about a million: its offset from the chunk's first byte (u32) and its length (u32) | when one of its rows is first read |
| `index/part-NNNNN.shared.arrow` | the rows whose value is stored in another chunk (a value shared with an earlier row), with their full location | with its part |
| `index.arrow` | the parts: first row and rows of each | at open |

`rows.arrow` then holds only the labels and other scalar columns.

A row's location is its group's object, at the group's first byte plus the row's offset, unless the shared table
lists the row with a location of its own. Opening the dataset reads about 0.2 bytes per row, instead of 16 bytes
per row for each blob column. A dataset of ten billion rows therefore opens with about 2.5 GB of index, rather than
160 GB per blob column. A machine, whether it reads a local disk or S3, loads only the parts that hold the rows
it reads, with one request per million rows.

## The other files

| file | holds |
|---|---|
| `text.arrow` | string columns that can be long or unique per row, such as `source` (the sample's key or path) and captions like the shards' `txt`; they are kept out of `rows.arrow` so planning reads only the small columns |
| `fragments.arrow` | contiguous row ranges as `fragment_id`, `first_row` and `rows`: a Lance dataset's fragments, or one range for indexed files |
| `columns.arrow` | one row per column: its name, its role (a blob, a scalar or a text column) and, for a blob, its kind: `codec`, `kind_role`, `dtype` and `shape` |
| `meta.arrow` | one row: the format version, the dataset's URI and version, the row count and the tool that built it. It is written last, so a manifest is complete once it exists |

A blob's kind says how its lane decodes it, here as JPEG images (the last line of the output below). Tensors
carry a `dtype` and a `shape`, and masks and point sets have their own roles.

## Reading it yourself

Any Arrow reader opens the tables, and nothing about them is private:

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
| a Lance dataset | [`forebay.lance.index`][forebay.lance.index] (needs pylance) |
| columns in memory, or media re-encoded on the way in | [`forebay.writer`](../reference/data.md#forebay.writer) and the `ingest_*` tools |
| a primed dataset | [`forebay.prime`][forebay.prime], [`forebay.prime_for`][forebay.prime_for] |

[Getting data in](../guides/ingest.md) has each in detail.
