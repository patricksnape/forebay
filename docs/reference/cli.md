# Command line

Use the `forebay` command to make a dataset or look at a machine without writing a script.
It is installed with Forebay. If the programs of your environment are not on the path, run
`python -m forebay` instead.

```bash
forebay --help
forebay index files data/ds 'images/**/*.jpg' --fields-from-path image-folder
forebay ingest parquet data/pq_ds 'data/train-*.parquet' --blobs image
forebay info
```

Each command calls one Python function, does what it does and prints the result.

## Arguments and output

`forebay COMMAND --help` lists the arguments of a command.

- **Options** have the names of the Python function's parameters, with dashes. `root_dir=`
  is `--root-dir`.
- **Lists** take their values one after another, as in `--columns label caption`. Put
  options after the paths, so that a path is not read as part of a list.
- **`--json`** prints the result as JSON on the standard output, and nothing else there.
  For a dataset, it has `dataset_dir`, `rows`, `columns` and `manifest_path`. The paths
  are absolute.
- **Warnings and the log** go to the standard error stream.

## Datasets where the data is { #forebay-index }

These commands write a manifest and leave the data where it is. Put a glob in quotes if
Forebay should expand it, which `**` needs. Files that the shell has expanded work too.

| Command | Calls |
|---|---|
| `forebay index files MANIFEST_DIR FILE_PATHS...` | [`forebay.index.files`][forebay.index.files] |
| `forebay index table MANIFEST_DIR ROWS_PATH --file-columns COLUMN...` | [`forebay.index.table`][forebay.index.table] on a `.csv`, `.tsv`, `.parquet` or `.jsonl` file |
| `forebay index shards MANIFEST_DIR SHARDS_DIR` | [`forebay.index.shards`][forebay.index.shards] |
| `forebay index tokens MANIFEST_DIR FILE_PATHS...` | [`forebay.index.tokens`][forebay.index.tokens] |
| `forebay index lines MANIFEST_DIR FILE_PATHS...` | [`forebay.index.lines`][forebay.index.lines] |
| `forebay index tfrecord MANIFEST_DIR FILE_PATHS...` | [`forebay.index.tfrecord`][forebay.index.tfrecord] |
| `forebay index lance MANIFEST_DIR LANCE_DIR` | [`forebay.index.lance`][forebay.index.lance] |
| `forebay index union MANIFEST_DIR DATASETS...` | [`forebay.index.union`][forebay.index.union] |

**Fields from the path.** `--fields-from-path` takes a pattern such as
`'{class}/{session}/**'`, and `--label` names the field that is the label. `image-folder`
and `parent` stand for `forebay.index.IMAGE_FOLDER` and `forebay.index.PARENT`.
`--relative-to-dir` is the directory that the pattern starts from.

**Features of a TFRecord.** This option reads two features into the columns `image` and
`label`. The types are `bytes`, `str`, `int` and `float`.

```bash
forebay index tfrecord data/tf_ds 'data/*.tfrecord' --features image/encoded=bytes:image image/class/label=int:label
```

**An existing dataset.** If `forebay ingest` wrote a dataset at MANIFEST_DIR, the command
stops with an error. `--overwrite` replaces that dataset and deletes its files.

**What needs Python.** Some arguments cannot be written on a command line:

- byte ranges and kinds of the files in a table (`forebay.index.File`);
- the class names of a table's columns;
- lists of floats in TFRecords;
- Zarr arrays.

## Datasets written from your data { #forebay-ingest }

These commands copy the data into a new dataset.

| Command | Calls |
|---|---|
| `forebay ingest images DATASET_DIR IMAGES_DIR` | [`forebay.ingest.images`][forebay.ingest.images] |
| `forebay ingest tensors DATASET_DIR TENSOR_PATHS...` | [`forebay.ingest.tensors`][forebay.ingest.tensors] |
| `forebay ingest parquet DATASET_DIR PARQUET_PATHS... --blobs COLUMN...` | [`forebay.ingest.parquet`][forebay.ingest.parquet] |
| `forebay ingest video DATASET_DIR MEDIA_PATHS...` | [`forebay.ingest.video`][forebay.ingest.video] |
| `forebay ingest volumes DATASET_DIR TASK_DIR` | [`forebay.ingest.volumes`][forebay.ingest.volumes] on a task of the Medical Segmentation Decathlon |
| `forebay ingest tokenize DATASET_DIR TEXT_PATHS... TOKENIZER` | [`forebay.ingest.tokenize`][forebay.ingest.tokenize] |

**An existing dataset.** A dataset already in DATASET_DIR is an error. `--overwrite`
replaces it, and deletes its files once the new one is complete. A directory with other
files in it is refused.

**Class names.** `--classes` gives the names in label order. It works for `images` and
`video`, and for `forebay index files` with `--fields-from-path`. Pass the classes of the
training split when you make the validation split, and a class has the same label in both.

**Order.** `--seed none` keeps the order of the input, as `seed=None` does.

**Chat messages.** `forebay ingest tokenize --chat` reads the field as chat messages, as
`forebay.ingest.Chat` does. Chat templates of your own, images and preference pairs need
Python.

**Loaders.** [`forebay.ingest.from_loader`][forebay.ingest.from_loader] takes a Python
object, so it has no command.

## This machine

| Command | What it does |
|---|---|
| `forebay info` | Prints [`forebay.capabilities()`][forebay.capabilities.capabilities]: the version, the GPUs, and what works on them. Add it to a bug report. |
| `forebay calibrate` | Measures this machine's video decoders and its copies to the GPU. The estimates of `Pipeline.explain` and `PlanView.estimate` then use the numbers. `--videos` measures your own files too. |
| `forebay video-savings FRAMES_DIRS...` | Measures how much smaller image sequences are as near-lossless video, and how exact the pixels stay. |
| `forebay report DATASET_DIR` | Writes the HTML report of [`forebay.quality.compare`][forebay.quality.compare] for a dataset of images. `--json` prints its numbers. |

## GPU kernels

| Command | What it does |
|---|---|
| `forebay kernels bundle BUNDLE_DIR --kernels MODULE:NAME` | Compiles kernels to ship with your code, as `forebay.kernels.bundle` does. |
| `forebay kernels compile OUT_DIR` | Compiles Forebay's own kernels, for a build of Forebay from source. |

## Errors

An error is one line on the standard error stream. Pass `--traceback`, before or after the
name of the command, to see the Python traceback.

| Exit code | Meaning |
|---|---|
| 1 | The command failed. |
| 2 | The arguments do not parse. |
| 130 | The command was interrupted. |
| 143 | The command was terminated (SIGTERM). |

If a `forebay ingest` does not finish, the dataset that was there stays as it was.
