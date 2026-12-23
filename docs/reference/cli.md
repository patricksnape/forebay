# Command line

Installing forebay installs the `forebay` command. `python -m forebay` runs the same command, for an environment whose
programs are not on the path. Each subcommand calls one Python function, does what it does and prints the result.

```bash
forebay --help
forebay index files data/ds 'images/**/*.jpg' --fields-from-path image-folder
forebay ingest parquet data/pq_ds 'data/train-*.parquet' --blobs image
forebay info
```

`forebay COMMAND --help` lists a command's arguments. An option has the name of the Python function's parameter, with
dashes: `root_dir=` is `--root-dir`. An option that takes a list takes its values one after another
(`--columns label caption`), so options come after the paths.

`--json` prints the result as JSON on the standard output, and nothing else there. For a dataset it has `dataset_dir`,
`rows`, `columns` and `manifest_path`, whose paths are absolute. Warnings and the log go to the standard error stream.

## Datasets where the data is { #forebay-index }

These write a manifest and leave the data in place. Quote a glob that forebay should expand, as `**` needs. Files that
the shell expanded work too.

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

- `--fields-from-path` takes a pattern such as `'{class}/{session}/**'`, and `--label` names its field that is the
  label. `image-folder` and `parent` stand for `forebay.index.IMAGE_FOLDER` and `forebay.index.PARENT`.
  `--relative-to-dir` is the directory that the pattern starts from.
- `forebay index tfrecord --features image/encoded=bytes:image image/class/label=int:label` reads two features into the
  columns `image` and `label`. The types are `bytes`, `str`, `int` and `float`.

A dataset that `forebay ingest` wrote at MANIFEST_DIR is an error. `--overwrite` replaces it, and deletes its files.

Some arguments have no spelling on a command line, so they need Python: byte ranges and kinds of a table's files
(`forebay.index.File`), the class names of a table's columns, lists of floats in TFRecords, and Zarr arrays.

## Datasets written from your data { #forebay-ingest }

These copy the data into a new dataset.

| Command | Calls |
|---|---|
| `forebay ingest images DATASET_DIR IMAGES_DIR` | [`forebay.ingest.images`][forebay.ingest.images] |
| `forebay ingest tensors DATASET_DIR TENSOR_PATHS...` | [`forebay.ingest.tensors`][forebay.ingest.tensors] |
| `forebay ingest parquet DATASET_DIR PARQUET_PATHS... --blobs COLUMN...` | [`forebay.ingest.parquet`][forebay.ingest.parquet] |
| `forebay ingest video DATASET_DIR MEDIA_PATHS...` | [`forebay.ingest.video`][forebay.ingest.video] |
| `forebay ingest volumes DATASET_DIR TASK_DIR` | [`forebay.ingest.volumes`][forebay.ingest.volumes] on a task of the Medical Segmentation Decathlon |
| `forebay ingest tokenize DATASET_DIR TEXT_PATHS... TOKENIZER` | [`forebay.ingest.tokenize`][forebay.ingest.tokenize] |

- A dataset already in DATASET_DIR is an error. `--overwrite` replaces it, and deletes its files once the new one is
  complete. A directory with other files in it is refused.
- `--classes` gives the class names in label order, for `images` and `video`, and for `forebay index files` with
  `--fields-from-path`. Pass a validation split the training split's, and the same class has the same label in both.
- `--seed none` keeps the order of the input, as `seed=None` does.
- `forebay ingest tokenize --chat` reads the field as chat messages, as `forebay.ingest.Chat` does. Chat templates of
  your own, images and preference pairs need Python.
- [`forebay.ingest.from_loader`][forebay.ingest.from_loader] takes a Python object, so it has no command.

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
| `forebay kernels compile OUT_DIR` | Compiles forebay's own kernels, for a build of forebay from source. |

## Errors

An error is one line on the standard error stream. The exit code is 2 when the arguments do not parse, 1 when the command
failed, 130 when it was interrupted, and 143 when it was terminated (SIGTERM). A `forebay ingest` that does not finish leaves the dataset that was
there as it was. `--traceback`, before or after the command's name, shows the Python traceback.
