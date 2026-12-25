r"""Index files as a forebay dataset, zero copy: a glob, a list of paths, or a table.

A table's columns are files / byte ranges.

```python
import forebay

forebay.index.files(
    "s3://bucket/ds",
    "s3://bucket/ds/train/**/*.jpg",
    fields_from_path=forebay.index.IMAGE_FOLDER,
)
forebay.index.table(
    "sintel/",
    rows,
    file_columns={
        "img1": forebay.index.File(),
        "img2": forebay.index.File(),
        "flow": forebay.index.File(offset=12),
    },
)
```

The manifest (`MANIFEST_DIR/_forebay`) points at the files themselves: every source reads them with
ranged reads, nothing is copied. Files live in one store (one filesystem / bucket / host), relative
paths starting from `root_dir` (default: the working directory); an `http(s)://` `root_dir` takes
a local or `s3://` `manifest_dir`. Rows of a table may share files or ranges (Sintel's clean / final
pairs share one flow file, neighbouring pairs share frames).
"""

from __future__ import annotations

import collections
import hashlib
import os
import pathlib
import re
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from forebay import _manifest as M
from forebay.index import _npy
from forebay._indexed import Indexed, no_match, resolver, written_to
from forebay.index._template import IMAGE_FOLDER, PARENT, Template, canonical, common_dir, glob_root
from forebay._inputs import (
    IMAGE_EXT,
    OTHER_IMAGE_EXT,
    OURS,
    check_names,
    is_image,
    json_rows,
    not_images,
    reading,
)
from forebay._output import Reindex, swapped
from forebay._paths import location, path_str

if TYPE_CHECKING:
    from forebay._typing import ArrowStream
    from forebay.kinds import Kind


@dataclass(frozen=True)
class File:
    """A column of files, for [`forebay.index.table`][forebay.index.table].

    Each value is a path, or `(path, offset, length)` to read only part of a file.

    Args:
        offset: The bytes to skip at the start of every file, such as 12 for the header of a `.flo`
            file.
        length: The bytes to read. `None` reads to the end.
        root_dir: Where relative paths start: a directory, or an `s3://` or `http(s)://` prefix.
            Absolute paths and URLs ignore it. `None` uses the table's `root_dir`.
        kind: What the files hold. `None` infers it from the extension. A column of whole `.npy`
            files is read as their arrays' data: each header is read once, when the column is
            indexed, and the kind is rows of the arrays' dtype, the first axis ragged
            (`Kind(forebay.Codec.RAW, dtype, (None, *row))`).
        fields_from_path: A [`Template`][forebay.index.Template] that reads more columns from each
            path."""

    offset: int = 0
    _: KW_ONLY
    length: int | None = None
    root_dir: str | os.PathLike[str] | None = None
    kind: "Kind | None" = None
    fields_from_path: "Template | None" = None


def _absolute(v: Any, resolve: Callable[[str], str]) -> Any:
    """A file column's value with its path absolute: a path, `(path, offset, length)` or `None`."""
    if v is None:
        return None
    if isinstance(v, (tuple, list)):
        return (resolve(path_str(v[0])), *v[1:])
    return resolve(path_str(v))


def _warn_blank(column: str, values: Sequence[Any]) -> None:
    """Warn about the rows of a table's file that name no file in `column`, if some rows do."""
    blank = [i for i, v in enumerate(values) if v is None]
    if blank:
        shown = ", ".join(map(str, blank[:5])) + (", ..." if len(blank) > 5 else "")
        warnings.warn(
            f"forebay.index.table: {len(blank)} of {len(values)} rows have no path in column "
            f"{column!r} (rows {shown}, counted from 0): their samples have no data",
            skip_file_prefixes=OURS,
        )


def index_table(
    manifest_dir: str | os.PathLike[str],
    rows: "list[dict[str, Any]] | Mapping[str, Sequence[Any]] | ArrowStream | None" = None,
    *,
    file_columns: Mapping[str, File] | None = None,
    scalars: Sequence[str] | None = None,
    root_dir: str | os.PathLike[str] | None = None,
    endpoint: str | None = None,
    key: str | None = None,
    rows_path: str | os.PathLike[str] | None = None,
    classes: Mapping[str, Sequence[str]] | None = None,
    overwrite: bool = False,
) -> Indexed:
    """Index a table in which each row refers to one or more files.

    ```python
    rows = {
        "img1": ["a/0.png", "a/1.png"],
        "img2": ["a/1.png", "a/2.png"],
        "flow": ["a/0.flo", "a/1.flo"],
    }
    file_columns = {
        "img1": forebay.index.File(),
        "img2": forebay.index.File(),
        "flow": forebay.index.File(offset=12),  # skip the header
    }
    indexed = forebay.index.table("data/sintel", rows, file_columns=file_columns)
    plan = forebay.Plan(indexed.dataset, global_batch_size=8)
    ```

    The files stay where they are. Columns that are not files become attributes, for filters,
    weights and [`Fields`][forebay.Fields]. Image sizes are read from the headers of local files,
    and a `duration` column from the decoded length of local audio files (`.wav`, `.flac`, `.mp3`,
    `.ogg`, `.oga`, `.opus`, `.m4a`, `.m4b`, `.aac`) when the table has none. For videos, forebay
    also stores an index of the frames.

    Args:
        manifest_dir: Where to write the manifest: a directory, or an `s3://` prefix. Open the
            result with `forebay.Dataset(manifest_dir)`.
        rows: The table: a list of dicts, a dict of lists, or any table with the Arrow stream
            interface (a pandas or polars DataFrame, a pyarrow Table, a DuckDB result). Nulls
            stay nulls. Give `rows` or `rows_path`, not both.
        file_columns: The columns that hold files. `None` or empty for a table of values only.
        scalars: The other columns to keep. `None` keeps all of them.
        root_dir: Where relative paths and patterns start: a directory, or an `s3://` or
            `http(s)://` prefix. Absolute paths and URLs ignore it. `None` starts from the working
            directory. All files must be in its store, or in that of `manifest_dir` with `None`.
        endpoint: The URL of an S3-compatible service.
        key: The column that identifies rows. `None` uses the paths of the first file column, or row
            numbers if there are no files.
        rows_path: The table as a `.csv`, `.tsv`, `.parquet` or `.jsonl` file, in place of `rows`.
            A CSV column is numbers when every cell is written as one, and text otherwise: `007`
            is text. A warning names the rows without a path in a file column.
        classes: For columns of names, the names in code order: `{"species": ["cat", "dog"]}`
            delivers cat as 0 and dog as 1. Pass the training split's to a validation split
            (`forebay.attributes(train).names`), which may not have every class. By default the
            codes follow the sorted names that the table has.
        overwrite: Replace a dataset that `forebay.ingest`, `forebay.writer` or `forebay.prime`
            wrote at `manifest_dir`, and delete those of its files that the new manifest does not
            name. An indexed dataset gets a new version without it.

    Returns:
        The result, as an `Indexed`. Pass its `dataset` to [`Plan`][forebay.Plan].

    Raises:
        FileExistsError: `manifest_dir` holds a dataset with files of its own, and `overwrite` is
            false.
        ValueError: Both or neither of `rows` and `rows_path` are given, a column in `file_columns`
            or `classes` is missing from the table, a name is not in its `classes`, an offset is
            past the end of its file, a file is in another store, or a `.npy` file is not a
            little-endian, C-order array of the column's first file's dtype and row shape (the
            message names the file).
        IsADirectoryError: A path is a directory.
        FileNotFoundError: None of the files exists. When some are missing, their rows are kept and
            a warning names them."""
    rows_path = None if rows_path is None else path_str(rows_path)
    if (rows is None) == (rows_path is None):
        raise ValueError(
            "forebay.index.table: pass the table as rows= or as rows_path=, exactly one of them"
        )
    if file_columns is not None and not isinstance(file_columns, Mapping):
        raise TypeError(
            f"forebay.index.table: file_columns={file_columns!r} is not a dict of the columns that "
            'hold files, such as {"image": forebay.index.File()}'
        )
    dataset_uri, out = written_to(manifest_dir, root_dir)
    place = Reindex("forebay.index.table", manifest_dir, overwrite, endpoint)
    table = rows_path if rows is None else rows
    assert table is not None
    return place.done(
        _index_table(
            dataset_uri,
            table,
            file_columns or {},
            scalars,
            out,
            endpoint,
            key,
            classes=classes,
            resolvers={
                c: resolver(manifest_dir, root_dir if spec.root_dir is None else spec.root_dir)
                for c, spec in (file_columns or {}).items()
            },
        )
    )


def _index_table(
    dataset_uri: str,
    rows: "str | list[dict[str, Any]] | Mapping[str, Sequence[Any]] | ArrowStream",
    files: Mapping[str, File],
    scalars: Sequence[str] | None = None,
    out: str | None = None,
    endpoint: str | None = None,
    key: str | None = None,
    categories: Mapping[str, Sequence[str] | None] = MappingProxyType({}),
    classes: Mapping[str, Sequence[str]] | None = None,
    *,
    resolvers: Mapping[str, Callable[[str], str]],
    builder: str = "forebay.index.table",
) -> Indexed:
    # `categories`: string columns declared categories, besides the file columns' path templates.
    # `resolvers`: what makes each file column's paths absolute.
    dataset_uri = location(dataset_uri)
    from forebay.annotations import _read_table

    from_file = isinstance(rows, str)
    if isinstance(rows, str) and rows.lower().endswith(".jsonl"):
        with reading(rows, "text"):
            text = pathlib.Path(rows).read_text(encoding="utf-8")
        rows = [row for _, row in json_rows(text.splitlines(), rows)]
    cols: dict[str, list[Any]]
    if isinstance(rows, list):
        cols = {k: [r.get(k) for r in rows] for k in dict.fromkeys(k for r in rows for k in r)}
    else:
        cols = _read_table(rows)
    n = len(next(iter(cols.values()), []))
    if not n:
        raise ValueError(f"{builder}: the table has no rows")
    for name, given in (
        ("file_columns", files),
        ("scalars", scalars or ()),
        ("key", () if key is None else (key,)),
    ):
        check_names(f"{builder}({name}=)", given, cols, "the table")
    for c in files:
        cols[c] = [None if isinstance(v, str) and not v.strip() else v for v in cols[c]]
        if from_file:
            _warn_blank(c, cols[c])
        cols[c] = [_absolute(v, resolvers[c]) for v in cols[c]]
    # Path templates: each file column's fields from its paths (as resolved), as columns.
    for c, spec in files.items():
        if spec.fields_from_path is not None:
            canon = [canonical(v if isinstance(v, str) else v[0]) for v in cols[c]]
            fields, names = spec.fields_from_path.columns(canon, common_dir(canon))
            categories = {**categories, **names}
            for k, v in fields.items():
                if k in cols:
                    raise ValueError(
                        f"file_columns[{c!r}].fields_from_path: its field {k!r} is already a "
                        "column of the table"
                    )
                cols[k] = v
    # Local video file columns: a media index per file, and the first's planner columns.
    files = dict(files)
    # Files whose problems a warning has named.
    named: set[str] = set()
    if "://" not in dataset_uri:
        first_video = True
        for c in list(files):
            vals = [v for v in cols[c] if isinstance(v, str)]
            # One video makes a column of videos, whatever its other files are named, images aside.
            if (
                any(v.lower().endswith(VIDEO_EXT) for v in vals)
                and not any(v.lower().endswith(IMAGE_EXT) for v in vals)
                and f"{c}_index" not in cols
            ):
                at = [i for i, v in enumerate(cols[c]) if isinstance(v, str)]
                videos = [cols[c][i] for i in at]
                named.update(videos)
                got = _media_indexes(dataset_uri, videos, c)
                idx: dict[str, list[Any]] = {k: [None] * n for k in got}
                for k, vv in got.items():
                    for i, x in zip(at, vv):
                        idx[k][i] = x
                cols[f"{c}_index"] = idx.pop("media_index")
                files[f"{c}_index"] = File()
                if first_video:
                    for k, vv in idx.items():
                        mine = cols.get(k)
                        cols[k] = (
                            vv
                            if mine is None
                            else [x if v is None else v for v, x in zip(mine, vv)]
                        )
                    first_video = False
    # Local audio file columns: each file's duration, which spans, buckets and budgets plan by.
    if "://" not in dataset_uri and "duration" not in cols:
        for c in files:
            vals = [v for v in cols[c] if v is not None]
            if (
                vals
                and all(isinstance(v, str) for v in vals)
                and all(str(v).lower().endswith(AUDIO_EXT) for v in vals)
                and files[c].offset == 0
                and files[c].length is None
            ):
                cols["duration"] = _durations(cols[c])
                break
    # Local image file columns: width / height from headers, for crop reporting and planning.
    if "://" not in dataset_uri and "width" not in cols and "height" not in cols:
        for c in files:
            vals = [v for v in cols[c] if v is not None]
            if (
                vals
                and all(isinstance(v, str) for v in vals)
                and any(v.lower().endswith(IMAGE_EXT + OTHER_IMAGE_EXT) for v in vals)
                and files[c].offset == 0
                and files[c].length is None
            ):
                sizes = _image_sizes(vals)
                if sizes is not None:
                    of = iter(sizes)
                    wh = [(0, 0) if v is None else next(of) for v in cols[c]]
                    cols["width"], cols["height"] = [w for w, _ in wh], [h for _, h in wh]
                break
    refs: dict[str, list[tuple[str, int, int | None] | None]] = {}
    for c, spec in files.items():
        out_c: list[tuple[str, int, int | None] | None] = []
        for v in cols[c]:
            if v is None:
                out_c.append(None)
            elif isinstance(v, (tuple, list)):
                out_c.append((str(v[0]), int(v[1]), None if v[2] is None else int(v[2])))
            else:
                out_c.append((str(v), spec.offset, spec.length))
        refs[c] = out_c
    uris = sorted({r[0] for c in refs for r in refs[c] if r is not None})
    M.check_same_store(dataset_uri, uris)
    need = sorted({r[0] for c in refs for r in refs[c] if r is not None and r[2] is None})
    size = dict(zip(need, M.sizes_of_present(need, endpoint)))
    dest = dataset_uri if out is None else out.rstrip("/\\").removesuffix("_forebay")
    _report_missing(
        [u for u in need if size[u] is None and u not in named],
        len(need),
        dest if builder == "forebay.index.files" else None,
    )
    # .npy file columns: each header is read once; the column holds the arrays' data as raw rows.
    npy_kinds: dict[str, Kind] = {}
    for c, spec in files.items():
        whole = [r for r in refs[c] if r is not None]
        if (
            spec.kind is None
            and whole
            and all(r[0].lower().endswith(".npy") and r[1] == 0 and r[2] is None for r in whole)
        ):
            there = [r if r is not None and size[r[0]] is not None else None for r in refs[c]]
            ranges, npy_kinds[c] = _npy.column_ranges(c, there, endpoint)
            refs[c] = [
                (r[0], 0, 0) if r is not None and got is None else got
                for r, got in zip(refs[c], ranges)
            ]
    obj = {u: i for i, u in enumerate(uris)}
    blobs: dict[str, tuple[list[int], list[int], list[int]]] = {}
    for c, rs in refs.items():
        o: list[int] = []
        off: list[int] = []
        ln: list[int] = []
        for r in rs:
            if r is None:
                o.append(0)
                off.append(0)
                ln.append(0)
                continue
            u, a, length = r
            if length is None:
                whole_len = size[u]
                if whole_len is not None and a > whole_len:
                    raise ValueError(f"{u}: offset {a} past the end ({whole_len} bytes)")
                length = 0 if whole_len is None else whole_len - a
            if length < 0:
                raise ValueError(f"{u}: length {length} is negative")
            o.append(obj[u])
            off.append(a)
            ln.append(length)
        blobs[c] = (o, off, ln)
    sc: dict[str, list[Any]] = {}
    keep = (
        [c for c in cols if c not in files]
        if scalars is None
        else list(scalars)
        + [
            k
            for c, spec in files.items()
            if spec.fields_from_path is not None
            for k in spec.fields_from_path.columns_named()
            if k not in scalars
        ]
    )
    first = next(iter(files), None)
    if key is not None:
        sc["source"] = [str(x) for x in cols[key]]
    elif first is not None:
        sc["source"] = [r[0] if r else None for r in refs[first]]
    else:
        # A table of values alone: its rows are their own keys.
        sc["source"] = [str(i) for i in range(n)]
    for c in keep:
        if c != "source":
            sc[c] = cols[c]
    for c in classes or {}:
        if c not in sc:
            raise ValueError(f"classes: no column {c!r} to keep (have {sorted(sc)})")
        if not all(v is None or isinstance(v, str) for v in sc[c]):
            raise ValueError(f"classes: column {c!r} holds numbers, which are its codes already")
    objects = [M.object_name(u) for u in uris]
    from forebay.kinds import infer

    maybe_kinds: dict[str, Kind | None] = {}
    for c, spec in files.items():
        spans = [r for r in refs[c] if r is not None]
        # (a stray file among images does not make the kind)
        images = (r for r in spans if r[0].lower().endswith(IMAGE_EXT))
        first_ref = next(images, spans[0] if spans else None)
        maybe_kinds[c] = (
            spec.kind
            if spec.kind is not None
            else npy_kinds.get(c) or (infer(first_ref[0], first_ref[1]) if first_ref else None)
        )
    kinds = {c: k for c, k in maybe_kinds.items() if k is not None}
    return M.write_indexed(
        dataset_uri,
        blobs,
        sc,
        objects,
        builder,
        out,
        endpoint,
        kinds,
        categories={**categories, **(classes or {})},
    )


#: The files forebay keeps beside a manifest, which no pattern means.
_OWN = re.compile(r"/(?:_forebay|_forebay_media)/|/data/(?:part|tokens|images)-[0-9a-f]{16}[-./]")


def _paths(
    where: str,
    files: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    resolve: Callable[[str], str],
    endpoint: str | None,
    dest: str | os.PathLike[str],
) -> list[str]:
    """The files of a pattern, or those of a list (or a file that lists them), by `resolve`.

    `where` names the function in messages, and `dest` is where the manifest goes.

    Raises:
        ValueError: There are none, or `files` is neither."""
    if isinstance(files, os.PathLike):
        files = path_str(files)
    listed = [files] if isinstance(files, str) else [path_str(f) for f in files]
    for path in listed:
        at = resolve(path)
        if "://" not in at and os.path.isdir(at):
            raise IsADirectoryError(
                f"{where}: {path!r} is a directory. Give a pattern of the files in it, such as "
                f"{_pattern_in(at, path)!r}"
            )
    if not isinstance(files, str):
        for path in map(path_str, files):
            if "*" in path and not os.path.exists(resolve(path)):
                raise ValueError(
                    f"file_paths: {path!r} is a pattern inside a list, and a list holds paths. "
                    "Pass one pattern as a string, or expand each with "
                    "glob.glob(pattern, recursive=True)"
                )
        if not len(files):
            raise ValueError(f"{where}(file_paths=): the list is empty")
        return [resolve(path_str(f)) for f in files]
    if any(ch in files for ch in "*?["):
        pattern = resolve(files)
        # (a manifest can be beside the files it is of)
        found = [
            u for u, _ in M.list_files(pattern, endpoint) if not _OWN.search(M._slashes_local(u))
        ]
        _warn_unmatched(files, pattern, found)
        if not found:
            raise no_match(where, files, pattern, dest)
        return found
    if files.endswith((".txt", ".lst", ".list")):
        with M.open_ranged(resolve(files), endpoint) as f:
            listing = f.read().decode()
        return [
            resolve(line.strip())
            for line in listing.splitlines()
            if line.strip() and not line.startswith("#")
        ]
    raise ValueError(
        f"file_paths={files!r}: not a pattern such as 'images/**/*.jpg', a list of paths, or a "
        ".txt, .lst or .list file of them. The arguments are (manifest_dir, file_paths)"
    )


def _pattern_in(directory: str, given: str) -> str:
    """A pattern for the files in `directory`, by the most common extension of the first ones."""
    seen: collections.Counter[str] = collections.Counter()
    for _, dirs, names in os.walk(directory):
        dirs[:] = sorted(d for d in dirs if not d.startswith((".", "_forebay")))
        seen.update(os.path.splitext(n)[1] for n in names if not n.startswith("."))
        if seen.total() >= 1000:
            break
    seen.pop("", None)
    ext = max(seen, key=lambda e: (seen[e], e)) if seen else ""
    return os.path.join(given, "**", "*" + ext)


#: Spellings of one format's extension.
_SPELLINGS = ((".jpg", ".jpeg", ".jpe", ".jfif"), (".tif", ".tiff"), (".jp2", ".j2k", ".j2c"))


def _warn_unmatched(given: str, pattern: str, found: Sequence[str]) -> None:
    """Warn of local files of the pattern's format that its extension leaves out (`.JPEG`)."""
    stem, ext = os.path.splitext(pattern)
    if "://" in pattern or not stem.endswith("*") or any(c in ext for c in "*?["):
        return
    same = next((s for s in _SPELLINGS if ext.lower() in s), (ext.lower(),))
    if same[0] not in IMAGE_EXT and same[0] not in VIDEO_EXT:
        return
    matched = set(found)
    left = [
        u
        for u, _ in M.list_files(stem)
        if u not in matched and os.path.splitext(u)[1].lower() in same
    ]
    if left:
        import warnings

        kinds = ", ".join(sorted({os.path.splitext(u)[1] for u in left}))
        warnings.warn(
            f"forebay: {given!r} matches {len(found):,} files and leaves out {len(left):,} of "
            f"the same format, named {kinds}, such as {left[0]}. To index them all, pass a list of "
            "paths",
            stacklevel=4,
        )


def index_files(
    manifest_dir: str | os.PathLike[str],
    file_paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    *,
    column: str = "image",
    fields_from_path: Template | None = None,
    root_dir: str | os.PathLike[str] | None = None,
    endpoint: str | None = None,
    overwrite: bool = False,
) -> Indexed:
    """Index a collection of files, with one row per file.

    ```python
    # One subfolder per class, as for torchvision's ImageFolder.
    indexed = forebay.index.files(
        "data/train", "data/images/**/*.jpg", fields_from_path=forebay.index.IMAGE_FOLDER
    )
    plan = forebay.Plan(indexed.dataset, global_batch_size=256)
    ```

    The files stay where they are. Image sizes are read from the headers of local JPEG, PNG and AVIF
    files, and are 0 for a file that is missing or damaged. When the sizes are known, batches also
    report each sample's crop box and flip, in `batch["crop"]` and `batch["flip"]`.

    Use [`forebay.index.table`][forebay.index.table] for several files per row, parts of files, or
    labels from a
        table.

    Args:
        manifest_dir: Where to write the manifest: a directory, or an `s3://` prefix. Open the
            result with `forebay.Dataset(manifest_dir)`.
        file_paths: A pattern such as `data/**/*.jpg`, a list of paths, or a `.txt`, `.lst` or
            `.list` file with one path per line. Relative ones, in a list or such a file too, start
            from `root_dir`, or from the working directory without it.
        column: The name of the column that holds the files.
        fields_from_path: How to read labels and other columns from each path. `IMAGE_FOLDER` uses
            the first folder as the class, and `PARENT` the folder that each file is in. Write a
            [`Template`][forebay.index.Template] for other layouts.
        root_dir: Where relative paths and patterns start: a directory, or an `s3://` or
            `http(s)://` prefix. Absolute paths and URLs ignore it. `None` starts from the working
            directory. All files must be in its store, or in that of `manifest_dir` with `None`.
        endpoint: The URL of an S3-compatible service.
        overwrite: Replace a dataset that `forebay.ingest`, `forebay.writer` or `forebay.prime`
            wrote at `manifest_dir`, and delete those of its files that the new manifest does not
            name. An indexed dataset gets a new version without it.

    Returns:
        The result, as an `Indexed`. Pass its `dataset` to [`Plan`][forebay.Plan].

    Raises:
        FileExistsError: `manifest_dir` holds a dataset with files of its own, and `overwrite` is
            false.
        ValueError: No files match, `file_paths` is not a pattern or a list, a path does not match
            `fields_from_path`, or a `.npy` file is not a little-endian, C-order array of the first
            file's dtype and row shape.
        FileNotFoundError: None of the files exists. When some are missing, their rows are kept and
            a warning names them."""
    if isinstance(manifest_dir, os.PathLike):
        manifest_dir = path_str(manifest_dir)
    if isinstance(file_paths, os.PathLike):
        file_paths = path_str(file_paths)
    resolve = resolver(manifest_dir, root_dir)
    paths = _paths("forebay.index.files", file_paths, resolve, endpoint, manifest_dir)
    rows: dict[str, list[Any]] = {column: paths}
    categories: Mapping[str, Sequence[str] | None] = {}
    # (Video files: index_table writes their media indexes, under DATASET/_forebay_media/.)
    if fields_from_path is not None:
        canon = [canonical(p) for p in paths]
        glob = isinstance(file_paths, str) and any(c in file_paths for c in "*?[")
        # A local glob in `/` form, so its fixed part ends at a separator on every platform.
        pattern = resolve(file_paths) if isinstance(file_paths, str) else ""
        root = (
            canonical(glob_root(pattern if "://" in pattern else pattern.replace(os.sep, "/")))
            + "/"
            if glob and isinstance(file_paths, str)
            else common_dir(canon)
        )
        root = root.rstrip("/") + "/" if root else ""
        folders: Sequence[str] = ()
        if glob and "://" not in pattern:
            below = pattern.replace(os.sep, "/")
            folders = fields_from_path.class_folders(root, below[len(glob_root(below)) :])
        fields, categories = fields_from_path.columns(canon, root, folders=folders)
        rows.update(fields)
    dataset_uri, out = written_to(manifest_dir, root_dir)
    place = Reindex("forebay.index.files", manifest_dir, overwrite, endpoint)
    return place.done(
        _index_table(
            dataset_uri,
            rows,
            files={column: File()},
            out=out,
            endpoint=endpoint,
            categories=categories,
            resolvers={column: resolve},
            builder="forebay.index.files",
        )
    )


VIDEO_EXT = (
    *(".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"),
    *(".flv", ".mpg", ".mpeg", ".m2ts", ".mts", ".3gp"),
)
AUDIO_EXT = (".wav", ".flac", ".mp3", ".ogg", ".oga", ".opus", ".m4a", ".m4b", ".aac")


def header_sizes(paths: Sequence[str]) -> list[tuple[int, int] | bytes | OSError]:
    """(width, height) of each local image from its header.

    A file without a header that forebay reads has its first bytes instead, and one that cannot be
    read the error.

    The first 64 KiB holds the header of almost every file (a JPEG's frame header follows its EXIF
    and ICC segments); a file whose header lies further in is read whole. Threads: the parser
    releases the GIL."""
    from concurrent.futures import ThreadPoolExecutor

    from forebay import _forebay

    def one(p: str) -> tuple[int, int] | bytes | OSError:
        try:
            with open(p, "rb") as f:
                head = f.read(1 << 16)
                try:
                    return _forebay.image_size(head)
                except ValueError:
                    pass
                # A file of another kind can be large, and has no header further in.
                if is_image(head):
                    try:
                        return _forebay.image_size(head + f.read())
                    except ValueError:
                        pass
                return head[:16]
        except OSError as e:
            return e

    with ThreadPoolExecutor(max_workers=min(32, (os.cpu_count() or 4) * 2)) as ex:
        return list(ex.map(one, paths, chunksize=64))


def _image_sizes(paths: Sequence[str]) -> list[tuple[int, int]] | None:
    """(width, height) of each local image from its header, or `None` if no header can be read.

    An image whose header cannot be read is 0 x 0. Warns of such files; files that do not exist are
    left to `_report_missing`."""
    sizes = header_sizes(paths)
    known = [s if isinstance(s, tuple) else (0, 0) for s in sizes]
    some = any(w > 0 for w, _ in known)
    kept = "Their rows are kept, and their samples fail when they are read: " + (
        "Plan(where='width > 0') leaves them out"
        if some
        else "leave the files out, and index again"
    )
    bad = {p: s for p, s in zip(paths, sizes) if isinstance(s, bytes)}
    if bad:
        warnings.warn(
            f"forebay.index: {len(bad)} of {len(paths)} files have no readable image header "
            f"({not_images(bad)}). {kept}",
            skip_file_prefixes=OURS,
        )
    closed = [e for e in sizes if isinstance(e, OSError) and not isinstance(e, FileNotFoundError)]
    if closed:
        warnings.warn(
            f"forebay.index: {len(closed)} of {len(paths)} images cannot be read ({closed[0]}). "
            f"{kept}",
            skip_file_prefixes=OURS,
        )
    return known if some else None


def _durations(paths: Sequence[str | None]) -> list[float]:
    """Each audio file's duration in seconds, as forebay's decoder decodes it.

    A file that cannot be read gets 0, and its samples fail when read."""
    from concurrent.futures import ThreadPoolExecutor

    from forebay import _forebay

    def one(p: str | None) -> float:
        if p is None:
            return 0.0
        try:
            return _forebay.audio_seconds(p)
        except RuntimeError:
            return 0.0

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        return list(ex.map(one, paths))


def _report_missing(gone: Sequence[str], of: int, dest: str | None) -> None:
    """Warn about the files that do not exist, or raise when that is all of them.

    Raises:
        FileNotFoundError: None of the files exists."""
    if not gone:
        return
    shown = ", ".join(gone[:3]) + (", ..." if len(gone) > 3 else "")
    if len(gone) == of:
        raise FileNotFoundError(
            f"forebay.index: none of the {of} files exists ({shown}); relative paths start from "
            "root_dir=, or from the working directory without it"
            + ("" if dest is None else swapped("forebay.index.files", dest, gone[0]))
        )
    warnings.warn(
        f"forebay.index: {len(gone)} of {of} files do not exist ({shown}). Their rows are kept, "
        "and their samples fail when they are read: restore the files or leave out their rows, and "
        "index again",
        skip_file_prefixes=OURS,
    )


def _report_bad_videos(column: str, seen: Mapping[str, tuple[bytes, dict[str, Any]] | str]) -> None:
    """Warn about the videos that cannot be read or decoded, or raise when that is all of them."""
    bad = [got for got in seen.values() if isinstance(got, str)]
    for p, got in seen.items():
        if not isinstance(got, str) and got[1].get("undecodable"):
            bad.append(f"{p}: {got[1]['undecodable']}")
    if not bad:
        return
    shown = "; ".join(bad[:3]) + ("; ..." if len(bad) > 3 else "")
    if len(bad) == len(seen):
        raise ValueError(
            f"column {column!r}: none of its {len(seen)} videos can be decoded ({shown})"
        )
    warnings.warn(
        f"forebay.index: {len(bad)} of {len(seen)} videos in column {column!r} cannot be decoded "
        f"({shown}); their rows are kept, and their samples fail when they are read. Leave them "
        "out or convert them, and index again",
        skip_file_prefixes=OURS,
    )


def _media_indexes(
    dataset_uri: str, paths: Sequence[str], column: str = "media"
) -> dict[str, list[Any]]:
    """Media facts of local video files.

    Columns `media_index` (sidecar index files under `DATASET/_forebay_media`), `duration`, `fps`,
    `frames`, `width`, `height`, `video_codec`. A file that cannot be read has no index and zeros,
    and one that no decoder takes keeps its index; both are named in a warning.

    Threads: the native indexer releases the GIL.

    Raises:
        ValueError: None of the files can be read and decoded.
    """
    from concurrent.futures import ThreadPoolExecutor

    from forebay import _forebay

    d = os.path.join(dataset_uri, "_forebay_media")
    os.makedirs(d, exist_ok=True)
    cols: dict[str, list[Any]] = {
        "media_index": [],
        "duration": [],
        "fps": [],
        "frames": [],
        "width": [],
        "height": [],
        "video_codec": [],
    }
    # Each file is read once: rows naming one video (e.g. one row per frame) share its index.
    unique = list(dict.fromkeys(paths))

    def one(p: str) -> tuple[bytes, dict[str, Any]] | str:
        try:
            return _forebay.ingest(p)
        except (OSError, RuntimeError) as e:
            return str(e)

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        seen = dict(zip(unique, ex.map(one, unique)))
    _report_bad_videos(column, seen)
    for p in paths:
        got = seen[p]
        if isinstance(got, str):
            cols["media_index"].append(None)
            for k in ("duration", "fps", "frames", "width", "height"):
                cols[k].append(0.0 if k in ("duration", "fps") else 0)
            cols["video_codec"].append("")
            continue
        index, s = got
        # Named by content: never rewritten, so every manifest version keeps its indexes.
        f = os.path.join(d, f"{column}-{hashlib.sha256(index).hexdigest()[:32]}.fbix")
        if not os.path.exists(f):
            tmp = f"{f}.{os.getpid()}.tmp"
            with open(tmp, "wb") as fh:
                fh.write(index)
            os.replace(tmp, f)
        cols["media_index"].append(f)
        duration = s.get("duration_s", 0.0)
        assert isinstance(duration, (int, float))
        cols["duration"].append(float(duration))
        for k in ("fps", "frames", "width", "height"):
            cols[k].append(s.get(k, 0))
        cols["video_codec"].append(s.get("video_codec", ""))
    return cols
