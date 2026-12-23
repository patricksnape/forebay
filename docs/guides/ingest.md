# Getting data in

A forebay source is a **manifest**: a few Arrow tables in one file under `<dataset>/_forebay/`. For every row, the
manifest records where the row's bytes are (object, offset and length) and holds its scalar columns, such
as labels, sizes and captions. Every source reads those byte ranges directly. The functions of
`forebay.index` leave the data where it is and write a manifest. The functions of `forebay.ingest` write a new
dataset, a copy of the data in packed media files. This page covers every way to make a manifest. [Your first pipeline](../getting-started/first-pipeline.md) uses
the first one.

## Which to use

| Your data | Use | Copies data? |
|---|---|---|
| Files in folders (images, video, audio), labelled by parent folder | [`forebay.index.files`](#files-and-folders) | no |
| Files described by a table (a DataFrame, CSV, Parquet, JSONL or a list of dicts), with several files per row, byte ranges, shared files or attributes | [`forebay.index.table`](#a-table-of-files-and-byte-ranges) | no |
| WebDataset `.tar` shards or stored `.zip` shards | [`forebay.index.shards`](#webdataset-shards) | no |
| TFRecord, JSONL or text lines | [`forebay.index.tfrecord`, `lines`](#tfrecord-and-lines) | no |
| Hugging Face or LAION style Parquet with embedded media | [`forebay.ingest.parquet`](#parquet) | yes (media bytes, verbatim) |
| An ImageFolder you want as one packed dataset | [`forebay.ingest.images`](#writing-a-dataset) | yes |
| Video files you want packed, optionally re-encoded to a short GOP | [`forebay.ingest.video`](#writing-a-dataset) | yes |
| `.safetensors` latents or embeddings | [`forebay.ingest.tensors`](#writing-a-dataset) | yes |
| Columns you have in memory (decoded frames, encoded tensors) | [`forebay.writer`](#writing-a-dataset) | yes |
| A Lance dataset, from another tool or published | [`forebay.index.lance`](#lance-datasets) | no |
| 3D volumes for patch training | [`forebay.ingest.volumes`](#volumes) | yes (chunked FBZC) |
| Text to tokenize, plain, as chats or as preference pairs | [`forebay.ingest.tokenize`](language-models.md) | yes (token ids) |
| A Python dataset or loader | [`forebay.ingest.from_loader`](custom-loaders.md#convert-an-existing-loader) | yes |
| Several indexed datasets mixed together | [`forebay.index.union`](#union-of-datasets) | no |
| A folder of videos, with no indexing step at all | [`SourceKind.FOLDER`](#video-folders-without-ingest) | no |
| Images for a quick local benchmark of IO shapes | [`build_pack`](#image-packs) | yes |

As a rule of thumb, start with `forebay.index.files` or `table`, which copy nothing and take seconds. Write a
packed dataset when the files are many small objects on an object store, because one packed object is read with
far fewer requests, or when you want the ingest to re-encode.

Except for token files, which are written locally, every function on this page accepts an S3 location
([Object stores](#object-stores)). They return a
[`forebay.index.Indexed`][forebay.index.Indexed]: the dataset as `.dataset`, ready for
`forebay.Plan(indexed.dataset, ...)`, and the manifest version they published as `.manifest_path`.

## Files and folders

[`forebay.index.files`][forebay.index.files] takes a glob, a `.txt`, `.lst` or `.list` file with one path
per line, or a Python list. With `fields_from_path=forebay.index.IMAGE_FOLDER` it adds two columns, as torchvision's
`ImageFolder` does: `class` holds each file's class, the first directory below the glob's fixed part, and
`label` its position in the sorted names. [Fields from paths](#fields-from-paths) reads other layouts. Local JPEG, PNG
and AVIF files also get `width` and `height`, read from each file's header. Aspect buckets and short-edge
canvases plan from them, and a pipeline that keeps the images' stored size checks them for one common size.

```python
--8<-- "snippets/ingest_index_files.py"
```

```text
['class', 'height', 'label', 'width'] 256 rows
{'image': Kind(codec=forebay.Codec.JPEG, dtype=None, shape=None)}
cat <- name of the first row's class
0 (4, 3, 64, 64) ['crop', 'draw', 'epoch', 'failures', 'flip', 'photo', 'position', 'row']
```

The column argument names the blob column. The same name is the batch key, and it is the column that
`forebay.Image("photo")` reads.

!!! note "Relative paths start from the working directory"
    A relative path or pattern passed to `index.files`, `tokens`, `lines`, `tfrecord` or `tokenize`, or a
    relative path in a file column of `index.table`, starts from the working directory. With `root_dir=`, it
    starts from that directory or prefix instead: `forebay.index.files("data/ds", "*.jpg",
    root_dir="data/images")` finds `data/images/*.jpg`. Absolute paths and URLs ignore `root_dir=`. The manifest
    records absolute paths, so the dataset reads the same files from any working directory. Pass `root_dir=`
    when the paths of a table come from a file made elsewhere, such as a CSV that names files relative to its
    own folder.

Indexing reads no pixels. For video files, it reads each file's packet table once, with the FFmpeg
libraries the wheel bundles (no external program), and stores forebay's media index beside the manifest, in `<dataset>/_forebay_media/`. It also adds the planner columns `duration`,
`fps`, `frames`, `width`, `height` and `video_codec`. A column is a column of videos when one of its files has a
video's extension. A file that cannot be read or decoded is named in a warning. Its row is kept, and its samples fail when a
loader reads them. Indexing raises when no video of the column can be decoded.

For local audio files (`.wav`, `.flac`, `.mp3`, `.ogg`, `.oga`, `.opus`, `.m4a`, `.m4b`, `.aac`), indexing adds a `duration` column
in seconds, the length forebay's decoder delivers, unless the table has one: spans, duration buckets and budgets plan
by it ([Audio](audio.md)). A FLAC file states its length (1,500 files in 0.03 s on a Ryzen 5 3600). Other formats are
decoded without keeping the samples (MP3: about 1,000 files a second). A file that cannot be read gets 0, and its
samples fail when a loader reads them.

### Missing and damaged files

One bad file does not stop the indexing. A warning gives the number of files that do not exist or have no readable
header, says what they are (`not images: 3 .txt`, or a format that forebay does not read, such as BMP and GIF), and
names the first three. Their rows are kept, so row numbers still match your list or table, and an
image's `width` and `height` are 0. In training, such a sample is replaced by another one of its batch. To leave
these rows out:

```python
plan = forebay.Plan(indexed.dataset, global_batch_size=256, where="width > 0")
```

[`pipe.check()`][forebay.Pipeline.check] reports how many such rows a plan still holds. Indexing raises when none of the
files exists, which usually means that the paths start from another directory.

### Indexing again

An index of a directory that holds an indexed dataset publishes a new version of it. `Indexed.replaced` is the version
that it took the place of, and `forebay index` prints it. The old versions stay until
[`Dataset.prune`][forebay.Dataset.prune]. A directory with a dataset that `forebay.ingest`, `forebay.writer` or
`forebay.prime` wrote is refused, because the new manifest would take the place of the only record of those files. Write
the manifest to another directory, or pass `overwrite=True`: the dataset is replaced, and its files that the new manifest
does not name are deleted.

### The command line

Run `forebay index files MANIFEST_DIR 'images/**/*.jpg' --fields-from-path image-folder`, or
`--fields-from-path '{class}/{session}/{_}' --label class` for a template of your own. The other functions have
commands too: [Command line](../reference/cli.md) lists them.

### Fields from paths

A file's path often says more than its class: the session, the camera, the frame number. A
[`forebay.index.Template`][forebay.index.Template] reads them. Each `{name}` in its pattern captures one path
segment, or part of one, as a column of the row, so the plan can filter, weight and group by it. `{name:d}` and
`{name:f}` capture numbers, `{name:**}` several segments, `{_}` a segment not kept, and `**/` any number of
directories. `label=` names the field that becomes `label` and `class`:

```python
--8<-- "snippets/ingest_template.py"
```

```text
{'class': 'ant', 'session': 's1', 'frame': 0, 'label': 0}
{'class': 'ant', 'session': 's1', 'frame': 2, 'label': 0}
classes: ['ant', 'zebra'] | val codes follow train's: [1]
```

The pattern is matched against each path below the glob's fixed part, or below the common directory of a list
of paths (`relative_to_dir=` sets another). Every path must match: one that does not raises an error naming it, rather than
a row quietly losing its fields. A string field is a category attribute however many files share each value.
A class folder that the glob covers and that has no matching file keeps its number, with a warning.
`classes=` fixes the codes, such as a validation split's to the training split's. For a table,
`forebay.index.table(classes={"species": names})` does the same, with the training split's
`forebay.attributes(train).names["species"]` as `names`.
Two layouts are ready-made:

| template | the class is |
|---|---|
| `forebay.index.IMAGE_FOLDER` (`"{class}/**"`) | the first directory below the root, at any depth below it, as torchvision's `ImageFolder` |
| `forebay.index.PARENT` (`"**/{class}/{_}"`, matched against the whole path) | the directory each file sits in |

They differ when classes hold subdirectories: for `ant/session1/frame.jpg`, `IMAGE_FOLDER` gives `ant` and
`PARENT` gives `session1`.

## A table of files and byte ranges

[`forebay.index.table`][forebay.index.table] is the general case. It indexes a table whose columns are
either files (`File()` columns) or other attributes. Use it for anything that is not "one file per row,
labelled by its folder", for example:

- several files per row, such as an image pair and its ground truth;
- a payload that starts after a header (`File(offset=12)`), or per-row `(path, offset, length)` tuples;
- the same file in several rows, such as neighbouring pairs that share a frame, or clean and final renders
  that share one flow file (the manifest holds each file once);
- labels and attributes from a CSV, Parquet or JSONL table.

```python
--8<-- "snippets/ingest_index_table.py"
```

```text
['pass', 'scene'] 8 rows
torch.Size([4, 4, 4]) [0.0, 0.0, 10.0, 10.0] [0.0, 0.0, 1.0, 1.0]
```

Every column that is not a file becomes a scalar column, which filters, weights, rules and `forebay.Fields` can
use ([Annotations](annotations.md)). Columns of strings more than half of which are distinct, such as `scene`
here, are stored as text rather than as attributes. The rows can also be given as a path to a `.csv`, `.tsv`, `.parquet` or `.jsonl`
file. A CSV column is numbers when every cell is written as one. `007` is not, so a column of such ids stays text.

### From a DataFrame

`forebay.index.table` takes any table with the Arrow stream interface (`__arrow_c_stream__`): a pandas or
polars DataFrame, a pyarrow Table, or a DuckDB result. Its columns are read as they are typed, and nulls stay
nulls. A pandas index is not a column of the table. Exporting a pandas DataFrame needs pyarrow.

```python
--8<-- "snippets/ingest_dataframe.py"
```

```text
256 rows; (8, 3, 64, 64) int64
True
```

A string column such as `label` is stored as a category, so `forebay.Fields` delivers its code.

## WebDataset shards

[`forebay.index.shards(manifest_dir, shards_dir)`][forebay.index.shards] scans every `.tar` (or stored `.zip`) under `shards_dir`
once, reading headers with ranged reads. It groups members into samples by key within each shard, so
`dir/abc.jpg` and `dir/abc.cls` both belong to sample `dir/abc`; the same key in two shards is two samples, as
WebDataset reads them. Each row's `key` column holds its key, `shard` its shard, and `source`, which is unique,
`<shard>#<key>`. Image members become the `image` blob column and `.cls`
members become the integer `label`. Small text members (`.txt`, `.json`, `.caption` and `.id`) become string
columns named by their extension, and every other binary extension gets a blob column of its own. The
manifest points into the shards, so nothing is extracted or copied. To keep it beside the shards, pass their own
directory as `manifest_dir`.

```python
--8<-- "snippets/ingest_shards.py"
```

```text
['label', 'shard'] 16 rows
(8, 3, 32, 32) [0 1 1 1 0 0 0 0]
```

Shards may be local, on `s3://` (listed by a pattern), or on `http(s)://` (given as an explicit list).
Zip members stored uncompressed are read as byte ranges. Deflated members cost one inflate per read, which
`zip -0` avoids. From the command line, run `forebay index shards MANIFEST_DIR SHARDS_DIR --pattern '*.tar'`.
[`zoo/clip_wds`](../examples/clip_wds.md) trains from shards this way.

## TFRecord and lines

[`forebay.index.tfrecord`][forebay.index.tfrecord] indexes TFRecord files that hold `tf.Example`s. It
parses each record once, at indexing time and without TensorFlow or protobuf, to find where its features'
bytes are. The `features` mapping says what each feature key becomes:

| Spec | Becomes |
|---|---|
| `Bytes(name)` | a blob column of zero-copy bytes inside the record, such as an encoded image |
| `Int(name)` / `Float(name)` | a scalar column; a missing value is `-1` or NaN, and a feature of another type is an error |
| `Str(name)` | a string scalar column |
| `FloatList(name, shape=)` | a blob of packed `float32`, read with `forebay.Tensor(name, dtype=forebay.DType.FLOAT32, shape=...)`. Without a shape the list is ragged, and `name_len` holds each record's count |

Without a features mapping (`features=None`), whole records are indexed as a `record` blob of serialized
`Example` bytes, for a `forebay.Python` source. Compressed TFRecords (GZIP or ZLIB) cannot be read as byte ranges, so
they are refused.

```python
--8<-- "snippets/ingest_tfrecord.py"
```

```text
['label'] 6 rows
[0.0, 1.0, 2.0, 3.0, 4.0, 5.0] [0, 1, 2, 0, 1, 2]
```

The example writes its TFRecord by hand so that it needs no TensorFlow. Your own records come from
wherever you already have them.

`forebay.index.lines` indexes JSONL or plain text, one row per line, into a `line` blob. It can also parse named
JSON keys into scalar columns. The files must be uncompressed: decompress a `.jsonl.gz` file first, or read it with
`forebay.ingest.tokenize`.

```python
--8<-- "snippets/ingest_lines.py"
```

```text
['score'] 6 rows
0 [38 38 38] [0, 1, 2]
```

The files are given as a glob (`dir/*.jsonl`), a list, or a `.txt` list of paths.

## Parquet

[`forebay.ingest.parquet`][forebay.ingest.parquet] is for Hugging Face image and audio datasets and for LAION and DataComp style tables. Parquet stores binary values
inside compressed pages, so they cannot be read as byte ranges. The ingest therefore copies the bytes of
each column of `blobs` verbatim, without re-encoding, into packed media files. It keeps every other
column, such as captions, labels and ids, as an ordinary column. A blob column may be plain binary or a
Hugging Face `{bytes, path}` struct.

The ingest writes the manifest with them. Numbers, booleans, strings and lists of numbers keep their type.
Other column types, such as timestamps, structs and lists of strings, are stored as text.
[`forebay.Text`][forebay.Text] reads captions from the manifest ([Text](text.md)).

```python
ds = forebay.ingest.parquet("data/pq_ds", "data/pq/*.parquet", ["image"]).dataset
pipe = (
    forebay.Pipeline(forebay.Plan(ds, global_batch_size=4, seed=0), forebay.Image())
    .transform(forebay.RandomResizedCrop(32), forebay.HFlip())
    .to_numpy(0)
)
# image uint8 [4, 3, 32, 32]
```

The ingest needs `pyarrow` to read the Parquet, so it is not one of the snippets the docs tests run. The
code above was run on a toy 8-row table and iterates as shown.

## Writing a dataset

When the media are not in files yet, or should change on the way in, forebay writes them: the media go into
Arrow media files in `data/`, everything else into the manifest. These are the same files
[priming](../concepts/priming.md) writes, so a written dataset reads like a primed one. A few large objects
read by byte range beat millions of small objects on S3.

| Function | Input | Columns |
|---|---|---|
| [`forebay.ingest.images`][forebay.ingest.images] | ImageFolder tree | `image` (the file's bytes verbatim), `class`, `label`, `width`, `height`, `source` |
| [`forebay.ingest.video`][forebay.ingest.video] | video and audio files | `media` (container bytes verbatim), `media_index`, `label`, `class`, `duration_s`, `width`, `height`, `fps`, ... |
| [`forebay.ingest.tensors`][forebay.ingest.tensors] | `.safetensors` (VAE latents, text embeddings) | one blob column per tensor of `keys=`, its dtype and shape recorded as the column's kind |

```python
images = forebay.ingest.images("data/img", "data/images")
latents = forebay.ingest.tensors(
    "data/lat", "data/lat_files", keys=["latent", "text"]
)
plan = forebay.Plan(images.dataset, global_batch_size=256)
```

Each function writes the manifest too, and logs how many rows it has written. If there is a dataset in the directory,
that is an error unless you pass `overwrite=True`. The new files are written beside the old ones, which are deleted
once the new manifest is there, so an interrupted run leaves the old dataset as it was. A job that is still reading
the old dataset then fails: write to a new directory while there is one. A directory that holds other files is refused.
 `endpoint=` writes to an S3-compatible store. Rows are written in a
seeded random order so that adjacent rows mix classes, which the cheaper shuffles rely on
([Shuffling and IO cost](../concepts/shuffle.md)). `seed=None` keeps the input order.

The class folders give `forebay.ingest.images` and `forebay.ingest.video` their labels, in the order of the sorted
names. A class folder without samples keeps its number, with a warning, so the labels do not depend on which files are
there. `classes=` gives the names in label order: pass a validation split `train.dataset.classes`, and a folder that the
training split does not have raises an error. For `forebay.ingest.video`, the class is the first folder below a
directory in `media_paths`. Pass the directory that holds the class folders: with the folders themselves, or a glob, the
files have no class, and a warning says so.

Files that are not images or media are left out with a warning that counts them by extension, and so are damaged ones.
A file that cannot be read, for a missing permission or a link to nowhere, is an error. A `.safetensors` file that is
damaged is one too, because `forebay.ingest.tensors` cannot tell what the row would have held.

`forebay.ingest.video` can re-encode on the way in, to H.264 with the audio copied. `gop=` puts a keyframe
every so many seconds, and `short_side=` scales the pictures down. These are what
[`Pipeline.explain()`][forebay.Pipeline.explain] suggests for long-GOP or oversized sources.
`transcode_audio=forebay.Codec.FLAC` encodes audio that forebay cannot decode again and leaves the video untouched. The result is an MP4 file, or
a Matroska file when the source is not MP4 or QuickTime.

From Python, [`forebay.writer`](../reference/data.md#forebay.writer) writes any columns: media as
`writer.Blob()`, lists of numbers as `writer.List(dtype)`, numbers as their NumPy dtype, and strings as one of
three types:

```python
from forebay import writer

schema = {
    "image": writer.Blob(),
    "label": np.int64,
    "speaker": writer.Category(),
    "caption": writer.Text(),
}
with writer.Writer("data/ds", schema) as w:
    w.write(
        {
            "image": jpegs,
            "label": labels,
            "speaker": speakers,
            "caption": captions,
        }
    )
```

A number column keeps the dtype it was written with, which `forebay.Fields` delivers. A
[`writer.Category()`][forebay.writer.Category] column is an attribute however many of its values differ, so
filters, weights and `forebay.Fields` can use a speaker or source name that most rows do not share. A
[`writer.Text()`][forebay.writer.Text] column is free text, read by `forebay.Text`, however often its values
repeat. A plain `str` column is a category when at most half its values differ, and text otherwise.

Array columns are encoded on the way in: [`writer.Image`][forebay.writer.Image] for pixel arrays,
[`writer.Video`][forebay.writer.Video] for RGB frames (H.264, with x264 in the `ffmpeg` program or with NVENC on
the GPU) and [`writer.Audio`][forebay.writer.Audio] for waveforms. The writer also records the size of each
image and video. A schema with one PNG, JPEG or FBZC image column or one video column gets `width` and `height`,
as `forebay.index.files` writes them. A schema with several, such as an image column beside a video column,
gets `<column>_width` and `<column>_height` for each. Each source looks for its column's own pair first, then for
`width` and `height`, so every column is read with its own sizes.

These functions read real media folders and take a while, so they are not part of the docs' tested snippets.
The dataset is opened later with `forebay.Dataset("data/img")`.

## Lance datasets

A Lance dataset needs only its manifest: [`forebay.index.lance`][forebay.index.lance] locates every row's
media in the dataset's own files, as `forebay.index` does for a TFRecord, without copying anything. It
needs pylance (`pip install 'forebay[lance]'`).

```bash
forebay index lance data/cinic data/cinic_test.lance --blobs image --columns label
```

The media column can be a Lance blob column, or a plain binary column (`pa.binary()`) in a dataset written
in Lance's legacy file format, as many Lance datasets published before blob columns existed are. That format
stores a column's values as raw bytes, back to back, followed by their positions, so each row's media is one
byte range; forebay reads those positions itself, since pylance does not expose them. The Lance release of
CINIC-10 indexes this way: all 90,000 rows in about a second. A plain binary column in a 2.x file is encoded
in pages and has no byte range, so the index refuses it: rewrite that column as a blob column, or
[prime](../concepts/priming.md) the dataset. A null in the media column is an empty value. Without `--columns`, every column of numbers, booleans or strings
goes into the manifest.

## Volumes

[`forebay.ingest.volumes`][forebay.ingest.volumes] writes a dataset for patch training on 3D images with label maps, such
as the Medical Segmentation Decathlon. Call
`forebay.ingest.volumes(dataset_dir, [(image, label), ...], preprocess=fn)` with NIfTI paths (read through
`nibabel`) or numpy arrays. [`forebay.ingest.msd_cases`][forebay.ingest.msd_cases] lists the cases of a task of the
Decathlon.

Each volume is stored as a grid of independently compressed FBZC chunks, so a
[`forebay.Tensor`][forebay.Tensor] source under `Plan(units=forebay.Boxes(...))` reads only the chunks a box
touches. The ingest also stores a per-label voxel index, so that box centres are drawn at planning time. Orientation, resampling
and intensity windows belong in the preprocess function, which primes them in once. See
[`zoo/medical_monai`](../examples/medical_monai.md).

The chunks' compression frame size, `frame_kb`, decides where they are best decoded. Small frames give the GPU
decoder enough independent work. On the spleen task on a Ryzen 5 3600 with an RTX 2060 SUPER and 32 GB, 8 KiB frames decoded on the GPU
delivered 1,106 to 1,721 boxes/s, against about 550 on the CPU, while using a third of the CPU time. With
64 KiB frames, GPU decoding was slower at batch 2. `forebay.Tensor(decompress=forebay.Decompress.AUTO)` therefore picks the GPU
only for frames of at most 16 KiB.

## Union of datasets

[`forebay.index.union`][forebay.index.union] writes a manifest whose rows are the rows of several datasets, in
order, with a `dataset` category column. It writes only a manifest and copies nothing. Mixtures, filters,
rules, resume and `plan.view` work across the parts as they do within one dataset. The blob and scalar
columns are the union of the parts' columns, and missing values are empty blobs or nulls. A number or bool
column keeps the dtype the parts wrote it with. Where the parts wrote it in different dtypes, it takes NumPy's
`result_type` of them (int32 and int16 give int32). int64 and uint64 give int64 when every value fits, and a
mix that no dtype holds exactly, such as a float with an integer past 2**53, is refused.
Classes are matched by name. Where integer labels have class names, as folder names give them, `label` is numbered
again by the joined list of names: the first part's in their order, then those that only later parts have. Integer
labels without names keep their values, so the same number in two parts is one class. A mix of the two cannot be
matched, and raises an error. A number or bool column
that some part lacks is null for that part's rows (NaN in a float column). A declared category stays a category, and a column
that is text in every part that has it stays text. All the parts and the output must live in one store.

```python
--8<-- "snippets/ingest_union.py"
```

```text
128 rows; ['dataset', 'height', 'width'] ['cats', 'dogs']
0 share of cats: 0.75
1 share of cats: 0.75
2 share of cats: 0.75
3 share of cats: 0.75
```

The mixture's proportion sets each part's share, and spreads it evenly, so every 32-item batch holds 24 cats.
`forebay.Mixture(..., spread=forebay.Spread.RANDOM)` places them at random instead, so batches vary around the share
([Mixtures](../concepts/sampling.md#mixtures)).

## Video folders without ingest

`forebay.Dataset(path, kind=forebay.SourceKind.FOLDER)` treats a plain folder of videos, local or on
`s3://`, as a dataset with no ingest step. Labels come from the first sub-directory. Indexes are built the
first time a file is touched and cached in `~/.cache/forebay/index`; S3 objects are
downloaded whole for this. `pipe.explain()` says what that costs and what ingesting would save. For
anything beyond a first run, run `forebay.index.files` over the videos to build the same indexes once, up front.

```python
--8<-- "snippets/ingest_video.py"
```

```text
folder: (4, 8, 3, 64, 64) torch.uint8 [0, 1, 0, 1]
['class', 'duration', 'fps', 'frames', 'height', 'label', 'video_codec', 'width'] 8 rows
indexed: (4, 8, 3, 64, 64) [0, 1, 0, 1]
```

See [Video](video.md) for reading clips.

## Image packs

[`forebay.writer.build_pack(pack_dir, images_dir)`][forebay.writer.build_pack] packs an ImageFolder tree, in a random order, into
`images.pack` and `images.idx`. [`forebay.Pack`][forebay.Pack] is the matching source. A pack is the
simplest single-file layout, and [Shuffling and IO cost](../concepts/shuffle.md) uses it to show what each
shuffle reads.

```python
--8<-- "snippets/ingest_pack.py"
```

```text
256 images packed
80 reads, 1.01 MB for 4 steps of 32 images
(32, 3, 64, 64) [0 3 3 1 3 2 0 2] [91. 14. 88. 82.]
```

A pack has no manifest and no attribute table, so the only label source is the ImageFolder directories, in
`batch["label"]`. Use a pack to study what each
shuffle reads with `plan.view`. For training, index the files or write a packed dataset.

## Object stores

Use local paths or `s3://bucket/prefix` to list inputs by glob and write a manifest beside the data.
For HTTP or HTTPS, supply explicit object URLs and a local manifest output directory. HTTP sources
cannot be listed by glob. For an S3-compatible store such as MinIO, use the same endpoint when
indexing and opening the dataset.

```python
import forebay

forebay.index.files(
    "s3://bucket/ds",
    "s3://bucket/ds/train/**/*.jpg",
    fields_from_path=forebay.index.IMAGE_FOLDER,
    endpoint="http://minio:9000",
)
ds = forebay.Dataset(
    "s3://bucket/ds", endpoint="http://minio:9000", region="us-east-1"
)
```

For `http(s)://` datasets, the indexers write the manifest to a local output directory that you then
serve, and `annotate` and `set_kinds` are read-only. The files of one dataset must live in one store.
Credentials come from the usual AWS environment. This example needs a bucket, so it is not run.

## Blobs, codecs and kinds

A blob column holds bytes that the sources decode according to its **kind**. A [`forebay.kinds.Kind`][forebay.kinds.Kind]
has a [`Codec`][forebay.Codec] (`JPEG`, `PNG`, `WEBP`, `AVIF`, `TIFF`, `JPEG2000`, `FBZC`, `RAW`, `NPY`, `H264`,
`HEVC`, `FLAC`, `WAV`, `AAC`, `UTF8` or `OPAQUE`). A kind says how the bytes decode, never what they are: whether
a column is an image, a mask, optical flow, points or boxes, and so how it follows an image's transforms, is
declared on its source (`role=`, `belongs_to=`; see [Augmentation](augment.md)). Raw tensors also carry a `dtype`
and a `shape`, whose axes are `None` where each value has its own length: `(None, 16)` holds any number of rows
of 16 values, and `(16, None, None, None)`, as `forebay.writer.Tensor` writes it, a latent whose frames and size
vary, each row's lengths in a column [`forebay.keys.dim_of(column, axis)`][forebay.keys.dim_of]. A source reads such
a column under a plan that batches one shape per step (`Clips(frames=(...))` with `Buckets(batch=)`).

The indexers infer the kind from the extension. For example, `.jpg` is JPEG, a `.flo` file read at
offset 12 is raw `float32`, and a `.npy` file is raw rows of its array's dtype: the indexer reads
each header once and records the range of the array's data, with the kind `(None, *row)`. A `.npy` file of
another dtype or row shape than the column's first, in Fortran order or big-endian, is refused, and the error names it. `.mp4` and
`.flac` are recognised too. Anything
unknown is `OPAQUE` and is handed to `forebay.Bytes` or `forebay.Python` as bytes. [`forebay.kinds.kinds(ds)`][forebay.kinds.kinds] reads the
kinds, and [`forebay.kinds.set_kinds(ds, {...})`][forebay.kinds.set_kinds] records corrections as a new manifest version,
which later versions keep.

[`forebay.writer.encode_blob`][forebay.writer.encode_blob] and [`forebay.writer.decode_blob`][forebay.writer.decode_blob] write and
read FBZC, forebay's own exact, chunked compression. The chunks decompress on the GPU with nvCOMP, so PCIe
carries compressed bytes. FBZC suits what JPEG cannot hold: lossless images (`uint8 [H, W, 3]`, read with
`forebay.Image(format=forebay.ImageFormat.FBZC)`), float32 optical flow and masks. Level 3 encodes fast, and level
19 is about 10% smaller for images but much slower.

```python
--8<-- "snippets/ingest_blobs.py"
```

```text
29406 bytes encoded of 32768 ; exact: True
Kind(codec=forebay.Codec.JPEG, dtype=None, shape=None)
forebay.Codec.OPAQUE
```

The random flow in the example is a worst case for compression; smooth fields compress much better.

## Limits

- Zero-copy indexers need the files to stay where they were indexed, and all the files of a dataset must
  be in one store.
- Parquet cannot be read as byte ranges, so forebay does not read it in place. Ingest it with
  `forebay.ingest.parquet`.
- Compressed TFRecords are refused. Zip members must be stored or deflated: deflated members cost one
  inflate per read, and other compression methods are refused.
- `forebay.ingest.parquet` needs `pyarrow` to read the Parquet.
