"""`forebay index`: datasets whose data stays where it is."""

from __future__ import annotations

import argparse
import pathlib

from forebay._cli._parser import (
    Command,
    Leaf,
    member,
    paths,
    print_indexed,
    template,
    template_options,
)
from forebay.index import TokenFormat
from forebay.options import DType

_MANIFEST_DIR = "where to write the manifest"
_FILE_PATHS = "a quoted glob, or files"
#: The types `forebay.index.tokens(dtype=)` takes.
_TOKEN_DTYPES = (DType.UINT16, DType.UINT32, DType.INT32)


def _files(a: argparse.Namespace) -> None:
    from forebay import index

    print_indexed(
        a,
        index.files(
            a.manifest_dir,
            paths(a.file_paths, listing=(".txt", ".lst", ".list")),
            column=a.column,
            fields_from_path=template(a),
            root_dir=a.root_dir,
            endpoint=a.endpoint,
            overwrite=a.overwrite,
        ),
    )


def _table(a: argparse.Namespace) -> None:
    from forebay import index

    print_indexed(
        a,
        index.table(
            a.manifest_dir,
            rows_path=a.rows_path,
            file_columns={c: index.File() for c in a.file_columns or ()},
            scalars=a.scalars,
            root_dir=a.root_dir,
            endpoint=a.endpoint,
            overwrite=a.overwrite,
            key=a.key,
        ),
    )


def _shards(a: argparse.Namespace) -> None:
    from forebay import index
    from forebay.index import _shards as defaults

    listed = None
    if a.shard_paths is not None:
        lines = pathlib.Path(a.shard_paths).read_text().splitlines()
        listed = [x.strip() for x in lines if x.strip()]
    print_indexed(
        a,
        index.shards(
            a.manifest_dir,
            a.shards_dir,
            pattern=a.pattern,
            image_ext=a.image_ext or defaults.IMAGE_EXT,
            text_ext=a.text_ext or defaults.TEXT_EXT,
            shard_paths=listed,
            endpoint=a.endpoint,
            overwrite=a.overwrite,
            key=index.Template(a.key) if a.key else None,
        ),
    )


def _tokens(a: argparse.Namespace) -> None:
    from forebay import index

    print_indexed(
        a,
        index.tokens(
            a.manifest_dir,
            paths(a.file_paths),
            format=a.format,
            dtype=a.dtype,
            fields_from_path=template(a),
            piece_mb=a.piece_mb,
            root_dir=a.root_dir,
            endpoint=a.endpoint,
            overwrite=a.overwrite,
        ),
    )


def _lines(a: argparse.Namespace) -> None:
    from forebay import index

    print_indexed(
        a,
        index.lines(
            a.manifest_dir,
            paths(a.file_paths),
            fields=a.fields,
            root_dir=a.root_dir,
            endpoint=a.endpoint,
            overwrite=a.overwrite,
            skip_header=a.skip_header,
        ),
    )


def _tfrecord(a: argparse.Namespace) -> None:
    from forebay import index

    kinds: dict[str, type[index.Bytes | index.Str | index.Int | index.Float]] = {
        "bytes": index.Bytes,
        "str": index.Str,
        "int": index.Int,
        "float": index.Float,
    }
    features: dict[str, index.Bytes | index.Str | index.Int | index.Float | index.FloatList] = {}
    for text in a.features or ():
        feature, _, spec = text.partition("=")
        kind, _, name = spec.partition(":")
        if not feature or kind not in kinds:
            a.usage_error(
                f"--features: {text!r} is not FEATURE=TYPE[:COLUMN], with TYPE one of "
                f"{', '.join(kinds)}"
            )
        features[feature] = kinds[kind](name or feature)
    print_indexed(
        a,
        index.tfrecord(
            a.manifest_dir,
            paths(a.file_paths),
            features=features or None,
            root_dir=a.root_dir,
            endpoint=a.endpoint,
            overwrite=a.overwrite,
        ),
    )


def _lance(a: argparse.Namespace) -> None:
    from forebay import index

    print_indexed(
        a,
        index.lance(
            a.manifest_dir,
            a.lance_dir,
            blobs=a.blobs,
            columns=a.columns,
            version=a.version,
            endpoint=a.endpoint,
            overwrite=a.overwrite,
            batch_rows=a.batch_rows,
        ),
    )


def _union(a: argparse.Namespace) -> None:
    from forebay import Dataset, index

    print_indexed(
        a,
        index.union(
            a.manifest_dir,
            [Dataset(d, endpoint=a.endpoint) for d in a.datasets],
            names=a.names,
            endpoint=a.endpoint,
            overwrite=a.overwrite,
        ),
    )


def _overwrite(p: Leaf) -> Leaf:
    return p.flag(
        "overwrite",
        "replace a dataset that 'forebay ingest' wrote at MANIFEST_DIR, and delete its files "
        "(without it, that is an error)",
    )


def add(commands: Command) -> None:
    """Add `forebay index`."""
    g = commands.group(
        "index",
        "make a dataset of data where it is, by writing a manifest",
        "Make a dataset of data where it is. The data is not copied: only a manifest is written, "
        "which records where each sample is. 'forebay ingest' writes a new dataset instead.",
    )
    p = g.leaf(
        "files",
        _files,
        "one file per sample",
        python="forebay.index.files",
    )
    p.positional("manifest_dir", _MANIFEST_DIR)
    p.positional("file_paths", _FILE_PATHS + ", or a .txt file with a path on each line", many=True)
    p.option("column", "the name of the column of files", default="image")
    template_options(p).root_dir().endpoint()
    _overwrite(p).json()

    p = g.leaf(
        "table",
        _table,
        "a table whose rows name one or more files",
        python="forebay.index.table, which also takes byte ranges, kinds and class names",
    )
    p.positional("manifest_dir", _MANIFEST_DIR)
    p.positional("rows_path", "the table: a .csv, .tsv, .parquet or .jsonl file")
    p.several(
        "file_columns",
        "COLUMN",
        "the columns that hold paths of files, which are the samples' media (without it, a dataset "
        "of the table's values only)",
    )
    p.several("scalars", "COLUMN", "the other columns to keep (default: all)")
    p.option("key", "the column that identifies rows", metavar="COLUMN")
    p.root_dir().endpoint()
    _overwrite(p).json()

    p = g.leaf("shards", _shards, "WebDataset shards (.tar, .zip)", python="forebay.index.shards")
    p.positional("manifest_dir", _MANIFEST_DIR + " (SHARDS_DIR: beside the shards)")
    p.positional("shards_dir", "the directory or URL that the shards are in")
    p.option("pattern", "the names of the shards", default="*.tar")
    p.several("image_ext", "EXT", "the extensions read as the column image")
    p.several("text_ext", "EXT", "the extensions stored as columns of text")
    p.option(
        "shard_paths",
        "a text file with a shard on each line, in place of --pattern (needed over http)",
        metavar="FILE",
    )
    p.option(
        "key", "read columns from each sample's key, such as '{split}/{id}'", metavar="PATTERN"
    )
    p.endpoint()
    _overwrite(p).json()

    p = g.leaf(
        "tokens",
        _tokens,
        "token files (Megatron, NumPy, datatrove, raw)",
        python="forebay.index.tokens",
    )
    p.positional("manifest_dir", _MANIFEST_DIR)
    p.positional("file_paths", _FILE_PATHS, many=True)
    formats, dtypes = (", ".join(m.value for m in e) for e in (TokenFormat, _TOKEN_DTYPES))
    p.option(
        "format",
        f"the files' format: {formats} (default: from the extension)",
        type=member(TokenFormat),
    )
    p.option("dtype", f"the ids' type, where the files do not say: {dtypes}", type=member(DType))
    p.option("piece_mb", "the largest size of a row, in MiB", type=int, default=1024, metavar="MB")
    template_options(p).root_dir().endpoint()
    _overwrite(p).json()

    p = g.leaf("lines", _lines, "text or JSONL files, one sample per line",
               python="forebay.index.lines")  # fmt: skip
    p.positional("manifest_dir", _MANIFEST_DIR)
    p.positional("file_paths", _FILE_PATHS, many=True)
    p.several("fields", "KEY", "the JSON keys to store as columns")
    p.flag("skip_header", "skip the first line of each file")
    p.root_dir().endpoint()
    _overwrite(p).json()

    p = g.leaf(
        "tfrecord",
        _tfrecord,
        "TFRecord files",
        python="forebay.index.tfrecord, which also takes lists of floats (FloatList)",
    )
    p.positional("manifest_dir", _MANIFEST_DIR)
    p.positional("file_paths", _FILE_PATHS, many=True)
    p.several(
        "features",
        "FEATURE=TYPE[:COLUMN]",
        "the features to read, such as image/encoded=bytes:image, with TYPE one of bytes, str, "
        "int, float (default: whole records)",
    )
    p.root_dir().endpoint()
    _overwrite(p).json()

    p = g.leaf("lance", _lance, "a Lance dataset (needs pylance)", python="forebay.index.lance")
    p.positional("manifest_dir", _MANIFEST_DIR + " (LANCE_DIR: beside the data)")
    p.positional("lance_dir", "the Lance dataset")
    p.several("blobs", "COLUMN", "the columns of media (default: all that can be read in place)")
    p.several("columns", "COLUMN", "the other columns to carry (default: all)")
    p.option("version", "the version of the dataset (default: the latest)", type=int, metavar="N")
    p.option("batch_rows", "how many rows are read at a time", type=int, default=65536, metavar="N")
    p.endpoint()
    _overwrite(p).json()

    p = g.leaf("union", _union, "several datasets joined into one", python="forebay.index.union")
    p.positional("manifest_dir", _MANIFEST_DIR)
    p.positional("datasets", "the directories of the datasets", many=True)
    p.several("names", "NAME", "a name for each dataset (default: its directory's)")
    p.endpoint()
    _overwrite(p).json()
