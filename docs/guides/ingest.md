# Getting data in

A forebay source is a **manifest**: a few Arrow files in `<dataset>/_forebay/` that record, for every
row, where its bytes are (object, offset, length) and its scalar columns (labels, sizes, captions).
Every lane then reads those byte ranges directly. Most indexers write only the manifest and leave your
files where they are; the Lance ingesters write a new packed dataset instead. This page covers every
way to make one. [Your first pipeline](../getting-started/first-pipeline.md) uses the first.

## Which to use

| Your data | Use | Copies data? |
|---|---|---|
| Files in folders (images, video, audio), label = parent folder | [`index_files`](#files-and-folders) | no |
| Files described by a table (CSV / Parquet / JSONL / list of dicts): several files per row, byte ranges, shared files, attributes | [`index_table`](#a-table-of-files-and-byte-ranges) | no |
| WebDataset `.tar` / stored `.zip` shards | [`index_shards`](#webdataset-shards) | no |
| TFRecord, JSONL / text lines | [`index_records`](#tfrecord-and-lines) | no |
| Hugging Face / LAION style Parquet with embedded media | [`ingest_parquet`](#parquet) | yes (media bytes, verbatim) |
| An ImageFolder you want as one packed Lance dataset | [`ingest_images_lance`](#lance-datasets) | yes |
| Video files you want packed, optionally re-encoded to a short GOP | [`ingest_lance`](#lance-datasets) | yes |
| `.safetensors` latents / embeddings | [`ingest_tensors_lance`](#lance-datasets) | yes |
| 3D volumes for patch training | [`ingest_volumes`](#volumes) | yes (chunked FBZC) |
| Several indexed datasets mixed together | [`union`](#union-of-datasets) | no |
| A folder of videos and you do not want any step | [`SourceKind.FOLDER`](#video-folders-without-ingest) | no |
| Images for a quick local benchmark of IO shapes | [`build_pack`](#image-packs) | yes |

Rule of thumb: start with `index_files` or `index_table` (zero copy, seconds). Pack into Lance when the
files are many small objects on an object store (one packed object is read with far fewer requests) or
when you want the ingest to re-encode.

All of them take an S3 location: see [Object stores](#object-stores).

## Files and folders

[`forebay.index.files`][forebay.index.files] takes a glob, a `.txt` / `.lst` / `.list` file with
one path per line, or a Python list. `label="parent"` adds `label` (codes of the sorted parent directory
names) and `class` (the names), as torchvision's `ImageFolder`.

```python
--8<-- "snippets/ingest_index_files.py"
```

```text
['class', 'label'] 256 rows
{'image': Kind(codec=forebay.Codec.JPEG, role=forebay.Role.IMAGE, dtype=None, shape=None)}
cat <- name of the first row's class
0 (4, 3, 64, 64) ['crop', 'epoch', 'failures', 'label', 'photo', 'position', 'row', 'skipped']
```

`column=` names the blob column; it is also the batch key and what `Pipeline.image(column=)` reads.

!!! warning "Relative file paths resolve against the dataset directory"
    A relative path listed as a file (a list for `index_files`, a `File()` column of `index_table`) is
    taken relative to the *dataset directory*, not the working directory. Write file paths absolute
    (`os.path.abspath(...)`) when they are relative to where you run. Globs are expanded from the working
    directory and stored absolute. The dataset location itself (`forebay.index.files("data/ds", ...)`,
    `forebay.Dataset("data/ds")`) may be relative.

Indexing reads no pixels. For video files it runs `ffprobe` once per file and stores forebay's media index
beside the manifest (`<dataset>/_forebay_media/`), together with the planner columns `duration`, `fps`,
`frames`, `width`, `height` and `video_codec`.

From the command line: `python -m forebay.tools.index_files DATASET 'images/**/*.jpg' --label parent`.

## A table of files and byte ranges

[`forebay.index.table`][forebay.index.table] is the general case: a table whose columns are files
(`File()` columns) or other attributes. Use it for anything that is not "one file per row, label from the
folder":

- several files per row (an image pair and its ground truth);
- a payload that starts after a header (`File(offset=12)`), or per-row `(path, offset, length)` tuples;
- the same file in several rows (neighbouring pairs share a frame; clean and final renders share one flow
  file). The manifest holds each file once.
- labels and attributes from a CSV / Parquet / JSONL table.

```python
--8<-- "snippets/ingest_index_table.py"
```

```text
['pass'] 8 rows
torch.Size([4, 4, 4]) [0.0, 0.0, 10.0, 10.0] [0.0, 0.0, 1.0, 1.0]
```

Every non-file column becomes a scalar column that `where=`, weights, rules and `.fields()` can use
([Annotations](annotations.md)). Columns of mostly distinct strings (here `scene`) are stored as text, not
as attributes. `rows=` also accepts a path to a `.csv`, `.parquet` or `.jsonl` file.

## WebDataset shards

[`forebay.index.shards(root)`][forebay.index.shards] scans every `.tar` (or stored `.zip`) under `root` once, reading
headers with ranged reads, and groups members into samples by key (`dir/abc.jpg` and `dir/abc.cls` are
sample `dir/abc`). Image members become the `image` blob column, `.cls` the integer `label`, and small
text members (`.txt`, `.json`, `.caption`, `.id`) string columns named by extension; other binary members get a
blob column per extension. The manifest points into the shards: nothing is extracted or copied.

```python
--8<-- "snippets/ingest_shards.py"
```

```text
['label'] 16 rows
(8, 3, 32, 32) [0 1 1 1 0 0 0 0]
```

Shards may be local, `s3://` (listed by `pattern`) or `http(s)://` (pass `shards=[...]`). Zip members
stored uncompressed are byte ranges; deflated members cost one inflate per read (`zip -0` avoids it).
Command line: `python -m forebay.tools.index_shards ROOT --pattern '*.tar'`.
[`zoo/clip_wds`](../examples/clip_wds.md) trains from shards this way.

## TFRecord and lines

[`forebay.index.tfrecord`][forebay.index.tfrecord] indexes TFRecord files holding `tf.Example`s. Each record is
parsed once, here, with no TensorFlow or protobuf, to find where its features' bytes are. `features` maps
a feature key to what it becomes:

| Spec | Becomes |
|---|---|
| `Bytes(name)` | a blob column: zero-copy bytes inside the record (an encoded image) |
| `Int(name)` / `Float(name)` | a scalar column (missing: `-1` / NaN) |
| `Str(name)` | a string scalar column |
| `FloatList(name, shape=)` | a blob of packed `float32`, read with `.tensor(name, ...)`; without `shape` the list is ragged and `name_len` holds each record's count |

With `features=None` whole records are indexed (a `record` blob of serialized `Example` bytes, for `.python()`).
Compressed (GZIP / ZLIB) TFRecords cannot be ranged and are refused.

```python
--8<-- "snippets/ingest_tfrecord.py"
```

```text
['label'] 6 rows
[0.0, 1.0, 2.0, 3.0, 4.0, 5.0] [0, 1, 2, 0, 1, 2]
```

(The example writes its TFRecord by hand, so it needs no TensorFlow; yours come from wherever you
already have them.)

`index_lines` indexes JSONL or plain text, one row per line (a `line` blob); `fields=` parses the named
JSON keys into scalar columns.

```python
--8<-- "snippets/ingest_lines.py"
```

```text
['score'] 6 rows
0 [38 38 38] [0, 1, 2]
```

`files` is a glob (`dir/*.jsonl`), a list, or a `.txt` list of paths.

## Parquet

`python -m forebay.tools.ingest_parquet OUT_URI 'data/train-*.parquet' --blob image [--blob audio]` is for
Hugging Face image / audio datasets and LAION / DataComp style tables. Parquet stores binary values inside
compressed pages, so they cannot be read as byte ranges; the ingest copies each `--blob` column's bytes
verbatim (no re-encode) into a packed Lance blob column and keeps every other column (captions, labels,
ids) as an ordinary column. A blob column may be plain binary or a Hugging Face `{bytes, path}` struct.
It then builds the manifest. Numbers, booleans, strings and lists of numbers keep their type; other column
types (timestamps, structs, lists of strings) are stored as their text. Captions are then read by
[`Pipeline.text`][forebay.Pipeline.text] straight from the Lance table ([Text](text.md)).

```bash
python -m forebay.tools.ingest_parquet data/lance_pq 'data/pq/*.parquet' --blob image
```

```python
ds = forebay.Dataset("data/lance_pq")
pipe = forebay.Pipeline(forebay.Plan(ds, batch=4, seed=0)).image(size=32).to_numpy(0)
# image uint8 [4, 3, 32, 32]
```

Needs `pyarrow` (to read the parquet), so it is not one of the snippets the docs test
runs; the command above was run on a toy 8-row table and iterates as shown.

## Lance datasets

A Lance dataset packs the media into a few large objects plus the manifest. One packed object read with
ranged reads beats millions of small objects on S3, and the ingester can transform on the way in. Lance is
built into forebay ([`forebay.lance`](../reference/lance.md) writes and reads Lance datasets), as is the
`forebay-manifest` command that builds a Lance dataset's manifest.

| Tool | Input | Columns |
|---|---|---|
| `ingest_images_lance OUT ROOT` | ImageFolder tree | `image` (JPEG bytes verbatim), `label`, `width`, `height`, `source` |
| `ingest_lance OUT FILE_OR_DIR...` | video / audio files | `media` (container bytes verbatim), `media_index`, `label`, `class`, `duration_s`, `width`, `height`, `fps`, ... |
| `ingest_tensors_lance OUT FILE_OR_DIR...` | `.safetensors` (VAE latents, text embeddings) | one blob column per `--keys` entry; dtype and shape in the schema metadata |

```bash
python -m forebay.tools.ingest_images_lance data/lance_img data/images
forebay-manifest data/lance_img --out data/lance_img/_forebay --blob image --column label

python -m forebay.tools.ingest_tensors_lance data/lance_lat data/lat --keys latent,text
forebay-manifest data/lance_lat --out data/lance_lat/_forebay --blob latent --blob text
```

```text
256 images, 4 classes -> data/lance_img
6 samples, tensors {'latent': ['float32', [4, 8, 8]], 'text': ['float32', [16]]} -> data/lance_lat
```

`ingest_images_lance` and `ingest_tensors_lance` write only the Lance table: run `forebay-manifest` after
them, as above. `ingest_lance` and `ingest_parquet` run it themselves (`--no-manifest` skips it). Rows are written in a seeded random order
(`--seed -1` keeps the input order) so adjacent rows mix classes, which the cheaper shuffles rely on
([Shuffling and IO cost](../concepts/shuffle.md)).

`ingest_lance` can re-encode on the way in: `--gop S` (a keyframe every S seconds) and `--short-side N`
(H.264, audio copied) are what [`Pipeline.explain()`][forebay.Pipeline.explain] suggests for long-GOP or
oversized sources; `--transcode-audio flac|aac` remuxes audio forebay cannot decode (video untouched).

These read real media folders and take a while, so they are not part of the docs' tested snippets.
Both examples above were run on toy data and read back through `Pipeline.image` and `Pipeline.tensor`.
The `Dataset` is then `forebay.Dataset("data/lance_img")`.

## Volumes

`forebay.tools.ingest_volumes` builds a Lance dataset for patch training (3D images with label maps, e.g.
Medical Segmentation Decathlon): `python -m forebay.tools.ingest_volumes OUT --msd Task09_Spleen --chunk 32`,
or `ingest(out, [(image, label), ...], preprocess=fn)` from Python (NIfTI paths via `nibabel`, or numpy
arrays). Each volume is stored as a grid of independently compressed FBZC chunks, so
[`Pipeline.patches`][forebay.Pipeline.patches] reads only the chunks a patch touches, plus a per-label voxel
index so patch centres are drawn at planning time. Orientation, resampling and intensity windows go in the
`preprocess` function: they are baked in once. See [`zoo/medical_monai`](../examples/medical_monai.md).

## Union of datasets

[`union`][forebay.tools.union.union] writes a manifest whose rows are the rows of several datasets in
order (a manifest only: nothing is copied), with a `dataset` category column. Mixtures, `where=`, rules,
resume and `plan_view` work across the parts as within one dataset. Blob and scalar columns are the union
of the parts' (missing values: empty blobs, nulls); all parts and the output live in one store.

```python
--8<-- "snippets/ingest_union.py"
```

```text
128 rows; ['dataset'] ['cats', 'dogs']
0 share of cats: 0.65625
1 share of cats: 0.65625
2 share of cats: 0.8125
3 share of cats: 0.875
```

`Mixture(proportion=)` sets the shares of the epoch, so a 32-item batch holds about 75% cats on average;
individual batches vary because batches are draws, not quotas ([Sampling and balance](../concepts/sampling.md)).

## Video folders without ingest

`forebay.Dataset(path, kind=forebay.SourceKind.FOLDER)` treats a plain folder of videos (local or `s3://`) as a
dataset with no ingest step. Labels come from the first sub-directory. Indexes are built on first touch
with `ffprobe` (S3 objects are downloaded whole for it) and cached in `~/.cache/forebay/index`.
`pipe.explain()` says what that costs and what ingesting would save. For anything beyond a first run,
`index_files` over the videos builds the same indexes once, up front.

```python
--8<-- "snippets/ingest_video.py"
```

```text
folder: (4, 8, 3, 64, 64) torch.uint8 [0, 1, 0, 1]
['class', 'duration', 'fps', 'frames', 'height', 'label', 'video_codec', 'width'] 8 rows
indexed: (4, 8, 3, 64, 64) [0, 1, 0, 1]
```

See [Video](video.md) for the video lane.

## Image packs

[`forebay.build_pack(root, out)`][forebay.build_pack] packs an ImageFolder tree into `images.pack` +
`images.idx` in a random order, and [`forebay.Pack`][forebay.Pack] is the source. A pack is the simplest
single-file layout; it is what [Shuffling and IO cost](../concepts/shuffle.md) uses to show what each
shuffle reads.

```python
--8<-- "snippets/ingest_pack.py"
```

```text
256 images packed
23 reads, 3.23 MB for 4 steps of 32 images
(32, 3, 64, 64) [0 3 3 1 3 2 0 2] [nan nan nan nan]
```

A pack is a single-file layout without a manifest, and has no attribute table: no `width` / `height`, so
`batch["crop"]` is NaN, and the only label source is the ImageFolder directories (`batch["label"]`). Use it
to study what each shuffle reads (`plan_view`); for training, index files or ingest to Lance.

## Object stores

Every indexer accepts `s3://bucket/prefix` locations (`gs://` and `http(s)://` locations are accepted too), and takes
`endpoint=` for S3-compatible stores such as MinIO. The manifest is uploaded beside the data, and the
dataset is opened with the same endpoint:

```python
import forebay

forebay.index.files("s3://bucket/ds", "s3://bucket/ds/train/**/*.jpg", label="parent", endpoint="http://minio:9000")
ds = forebay.Dataset("s3://bucket/ds", endpoint="http://minio:9000", region="us-east-1")
```

For `http(s)://` datasets the indexers write the manifest to `out=` (a local directory you then serve);
`annotate` and `set_kinds` are read-only there. Files of one dataset must live in one store. Credentials
come from the usual AWS environment. This example needs a bucket, so it is not run.

## Blobs, codecs and kinds

A blob column is bytes the lanes decode by **kind**: a [`forebay.Kind`][forebay.Kind] with a
[`Codec`][forebay.Codec] (`JPEG`, `PNG`, `WEBP`, `AVIF`, `FBZC`, `RAW`, `NPY`, `H264`, `HEVC`, `FLAC`,
`WAV`, `AAC`, `UTF8`, `OPAQUE`), a `Role` (how the column behaves under joint geometric transforms: image,
mask, vector field, depth, points, boxes) and, for raw tensors, `dtype` and `shape`. The indexers infer
the kind from the extension (`.jpg` is a JPEG image, a `.flo` read at offset 12 is raw `float32` vector
field, `.npy`, `.mp4`, `.flac`, ...); anything unknown is `OPAQUE`, handed to `.python()` as bytes.
[`forebay.kinds(ds)`][forebay.kinds] reads them; [`forebay.set_kinds(ds, {...})`][forebay.set_kinds] records
corrections in `_forebay/kinds.json` without touching the manifest.

[`forebay.encode_blob`][forebay.encode_blob] / [`forebay.decode_blob`][forebay.decode_blob] write and read forebay's
own exact, chunked compression (FBZC): chunks decompress on the GPU with nvCOMP, so PCIe carries
compressed bytes. It suits what JPEG cannot hold: lossless images (`uint8 [H, W, 3]`, read with
`.image(format=forebay.ImageFormat.FBZC)`), float32 optical flow, masks. `level=3` encodes fast, `19` is about
10% smaller for images and much slower.

```python
--8<-- "snippets/ingest_blobs.py"
```

```text
29406 bytes encoded of 32768 ; exact: True
Kind(codec=forebay.Codec.JPEG, role=forebay.Role.IMAGE, dtype=None, shape=None)
forebay.Codec.OPAQUE
```

The random flow in the example is a worst case for compression; smooth fields compress much better.

## Limits

- Zero-copy indexers need the files to stay where they were indexed, and to be one store per dataset.
- Parquet cannot be ranged: ingest it (`ingest_parquet`); forebay does not read it in place.
- Compressed TFRecords and non-stored zip members other than deflate are refused or cost an inflate per read.
- `ingest_parquet` needs `pyarrow` to read the parquet.
