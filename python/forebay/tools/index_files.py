"""Index files as a forebay dataset, zero copy: a glob, a list of paths, or a table.

A table's columns are files / byte ranges.

From the command line:

    python -m forebay.tools.index_files DATASET 'images/**/*.jpg' [--path image-folder | '{class}/{_}' --label class]
    python -m forebay.tools.index_files DATASET paths.txt            # one path / URL per line

From Python:

```python
import forebay

forebay.index.files("s3://bucket/ds", "s3://bucket/ds/train/**/*.jpg", path=forebay.index.IMAGE_FOLDER)
forebay.index.table("sintel/", rows, files={"img1": forebay.index.File(), "img2": forebay.index.File(), "flow": forebay.index.File(offset=12)})
```

The manifest (`DATASET/_forebay`; uploaded for `s3://`, written to `out=` for `http(s)://`) points
at the files themselves: every lane reads them with ranged reads, nothing is copied. Files live in
the dataset's store (one filesystem / bucket / host). Rows of a table may share files or ranges
(Sintel's clean / final pairs share one flow file, neighbouring pairs share frames).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from forebay.tools import _manifest as M
from forebay.tools import _npy
from forebay.tools._indexed import Indexed
from forebay.tools._template import IMAGE_FOLDER, PARENT, Template, canonical, common_dir, glob_root
from forebay._paths import location

if TYPE_CHECKING:
    from forebay.kinds import Kind


@dataclass(frozen=True)
class File:
    """A file column of [`forebay.index.table`][forebay.index.table].

    Each row's value is a path / URI (relative ones resolve against `root`), or a
    `(path, offset, length)` tuple that overrides `offset` and `length` for that row.

    Args:
        offset: Bytes to skip at the start of each file (a header, e.g. `12` for a `.flo` payload).
        length: Bytes to read after `offset`. `None`: to the end of the file.
        root: The directory or URI relative paths resolve against. `None`: the dataset.
        kind: The [`Kind`][forebay.kinds.Kind] of the column. `None`: inferred from the first file's extension. A
            column of whole `.npy` files is read as their arrays' data: each file's header is read once, when the
            column is indexed, and the kind is raw rows of the arrays' dtype, the first axis ragged
            (`Kind(forebay.Codec.RAW, dtype, (None, *row))`).
        path: Fields to read from each file's path (`forebay.index.Template`), added as columns. `None`: none.
    """

    offset: int = 0
    length: int | None = None
    root: str | None = None
    kind: "Kind | None" = None
    path: "Template | None" = None


def _resolve(v: str, root: str) -> str:
    if "://" in v or os.path.isabs(v):
        return v
    return root.rstrip("/") + "/" + v


def index_table(dataset_uri: str, rows: "str | list[dict[str, Any]] | Mapping[str, Sequence[Any]]", files: Mapping[str, File],
                scalars: Sequence[str] | None = None, out: str | None = None, endpoint: str | None = None,
                key: str | None = None) -> Indexed:
    """Index a table whose columns are files or byte ranges, and write its manifest.

    The `files` columns become blob columns; the other columns become scalar columns (attributes:
    `where` / weights / rules / `.fields()`). Local video file columns also get a `<column>_index`
    sidecar column (forebay's media index per file, under `DATASET/_forebay_media/`) and, for the
    first video column, the planner columns `duration`, `fps`, `frames`, `width`, `height` and
    `video_codec`. The first local image column (JPEG, PNG, AVIF) gets `width` and `height` from each file's
    header, unless the rows give them.

    ```python
    index_table("sintel/", rows, files={"img1": File(), "img2": File(), "flow": File(offset=12)})
    ```

    Args:
        dataset_uri: The dataset's location (a directory, `s3://` bucket path, or `http(s)://`
            URL); relative file paths resolve against it, and all files must live in its store.
        rows: A list of dicts, a dict of lists, or a `.csv` / `.parquet` / `.jsonl` path.
        files: The file columns, `{column: File()}`. Empty for a table of values alone (a recommender's
            interactions): its rows are planned and read with `Pipeline.fields`.
        scalars: The columns to keep as scalar columns. `None`: every column that is not a file column.
        out: Where to write the manifest for `http(s)://` datasets. `None`: in the dataset.
        endpoint: An S3 endpoint override (e.g. MinIO). `None`: the default.
        key: The row-key column. `None`: the first file column's paths, as `source` (with no file column, the
            row numbers).

    Returns:
        An `Indexed`: the indexed data as `.dataset`, ready for `forebay.Plan`, and the manifest version written as
        `.manifest_path`.

    Raises:
        ValueError: A `files` column is missing from `rows`, an offset is past the end of its file, the files
            are not all in the dataset's store, or a column's `.npy` file is not an array of the column's first
            file's dtype and row shape, little-endian and in C order (the error names the file).
    """
    return _index_table(dataset_uri, rows, files, scalars, out, endpoint, key)


def _index_table(dataset_uri: str, rows: "str | list[dict[str, Any]] | Mapping[str, Sequence[Any]]",
                 files: Mapping[str, File], scalars: Sequence[str] | None = None, out: str | None = None,
                 endpoint: str | None = None, key: str | None = None, categories: Sequence[str] = ()) -> Indexed:
    # (`index_table`; `categories`: string columns declared categories besides the file columns' path templates')
    dataset_uri = location(dataset_uri)
    from forebay.annotations import _read_table

    if isinstance(rows, str) and rows.endswith(".jsonl"):
        import json

        rows = [json.loads(line) for line in pathlib.Path(rows).read_text().splitlines() if line.strip()]
    cols: dict[str, list[Any]]
    if isinstance(rows, list):
        cols = {k: [r.get(k) for r in rows] for k in dict.fromkeys(k for r in rows for k in r)}
    else:
        cols = _read_table(rows)
    n = len(next(iter(cols.values())))
    for c in files:
        if c not in cols:
            raise ValueError(f"files: no column {c!r} (have {sorted(cols)})")
    # Path templates: each file column's fields from its paths (as resolved), as columns.
    for c, spec in files.items():
        if spec.path is not None:
            canon = [canonical(_resolve(v if isinstance(v, str) else v[0], spec.root or dataset_uri))
                     for v in cols[c]]
            for k, v in spec.path.columns(canon, common_dir(canon)).items():
                if k in cols:
                    raise ValueError(f"files[{c!r}].path: its field {k!r} is already a column of the table")
                cols[k] = v
    # Video file columns (local): forebay's media index per file as a sidecar `<column>_index`
    # (under the dataset directory), the first video column's planner columns (duration, fps, ...).
    files = dict(files)
    if "://" not in dataset_uri:
        first_video = True
        for c in list(files):
            vals = [v for v in cols[c] if isinstance(v, str)]
            if vals and all(v.lower().endswith(VIDEO_EXT) for v in vals) and f"{c}_index" not in cols:
                root = files[c].root or dataset_uri
                idx = _media_indexes(dataset_uri, [_resolve(v, root) for v in cols[c]], c)
                cols[f"{c}_index"] = idx.pop("media_index")
                files[f"{c}_index"] = File()
                if first_video:
                    for k, vv in idx.items():
                        cols.setdefault(k, vv)
                    first_video = False
    # Image file columns (local): the first one's `width` and `height` from each file's header, so batches report
    # the crop and flip each sample drew (`batch["crop"]`) and short-edge / bucket planning has the sizes.
    if "://" not in dataset_uri and "width" not in cols and "height" not in cols:
        for c in files:
            vals = [v for v in cols[c] if isinstance(v, str)]
            if vals and len(vals) == len(cols[c]) and all(v.lower().endswith(IMAGE_EXT) for v in vals) \
                    and files[c].offset == 0 and files[c].length is None:
                sizes = _image_sizes([_resolve(v, files[c].root or dataset_uri) for v in vals])
                if sizes is not None:
                    cols["width"], cols["height"] = [w for w, _ in sizes], [h for _, h in sizes]
                break
    # Resolve every file value to (uri, offset, length or None).
    refs: dict[str, list[tuple[str, int, int | None] | None]] = {}
    for c, spec in files.items():
        root = spec.root or dataset_uri
        out_c: list[tuple[str, int, int | None] | None] = []
        for v in cols[c]:
            if v is None:
                out_c.append(None)
            elif isinstance(v, (tuple, list)):
                out_c.append((_resolve(str(v[0]), root), int(v[1]), None if v[2] is None else int(v[2])))
            else:
                out_c.append((_resolve(str(v), root), spec.offset, spec.length))
        refs[c] = out_c
    uris = sorted({r[0] for c in refs for r in refs[c] if r is not None})
    M.check_same_store(dataset_uri, uris)
    # (.npy file columns: each header is read once, and the column holds the arrays' data as raw rows)
    npy_kinds: dict[str, Kind] = {}
    for c, spec in files.items():
        whole = [r for r in refs[c] if r is not None]
        if spec.kind is None and whole and all(
                r[0].lower().endswith(".npy") and r[1] == 0 and r[2] is None for r in whole):
            refs[c], npy_kinds[c] = _npy.column_ranges(c, refs[c], endpoint)
    need = sorted({r[0] for c in refs for r in refs[c] if r is not None and r[2] is None})
    size = dict(zip(need, M.sizes(need, endpoint)))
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
                length = size[u] - a
            if length < 0:
                raise ValueError(f"{u}: offset {a} past the end ({size[u]} bytes)")
            o.append(obj[u])
            off.append(a)
            ln.append(length)
        blobs[c] = (o, off, ln)
    sc: dict[str, list[Any]] = {}
    keep = [c for c in cols if c not in files] if scalars is None else list(scalars) + [
        k for c, spec in files.items() if spec.path is not None for k in spec.path.columns_named() if k not in scalars]
    first = next(iter(files), None)
    if key is not None:
        sc["source"] = [str(x) for x in cols[key]]
    elif first is not None:
        sc["source"] = [r[0] if r else None for r in refs[first]]
    else:  # (a table of values alone: its rows are their own keys)
        sc["source"] = [str(i) for i in range(n)]
    for c in keep:
        if c != "source":
            sc[c] = cols[c]
    objects = [M.object_name(u) for u in uris]
    from forebay.kinds import infer

    maybe_kinds: dict[str, Kind | None] = {}
    for c, spec in files.items():
        first_ref = next((r for r in refs[c] if r is not None), None)
        maybe_kinds[c] = spec.kind if spec.kind is not None else npy_kinds.get(c) or (
            infer(first_ref[0], first_ref[1]) if first_ref else None)
    kinds = {c: k for c, k in maybe_kinds.items() if k is not None}
    cats = [*categories, *(k for spec in files.values() if spec.path is not None for k in spec.path.categories())]
    return M.write_indexed(dataset_uri, blobs, sc, objects, "forebay.tools.index_files", out, endpoint, kinds,
                           categories=cats)


def _paths(files: str | list[str] | tuple[str, ...], endpoint: str | None = None) -> list[str]:
    if isinstance(files, (list, tuple)):
        return [str(f) for f in files]
    if any(ch in files for ch in "*?["):
        return [u for u, _ in M.list_files(files, endpoint)]
    if files.endswith((".txt", ".lst", ".list")):
        with M.open_ranged(files, endpoint) as f:
            listing = f.read().decode()
        return [line.strip() for line in listing.splitlines() if line.strip() and not line.startswith("#")]
    raise ValueError("files: a glob, a .txt / .lst list of paths, or a Python list")


def index_files(dataset_uri: str, files: str | list[str] | tuple[str, ...], column: str = "image",
                path: Template | None = None, out: str | None = None, endpoint: str | None = None) -> Indexed:
    """Index files as rows with one blob column, and write the manifest.

    Relative paths resolve against the dataset. See
    [`forebay.index.table`][forebay.index.table] for several file columns, byte ranges or
    other labels.

    ```python
    index_files("s3://bucket/ds", "s3://bucket/ds/train/**/*.jpg", path=forebay.index.IMAGE_FOLDER)
    ```

    Args:
        dataset_uri: The dataset's location (a directory, `s3://` bucket path, or `http(s)://` URL).
        files: A glob (`*`, `?`, `[`), the path of a `.txt` / `.lst` / `.list` file with one path / URL
            per line (blank and `#` lines skipped), or a Python list of paths.
        column: The blob column's name.
        path: Fields to read from each file's path (`forebay.index.Template`): its named fields become
            columns, and its label field `label` and `class`. `forebay.index.IMAGE_FOLDER` labels by the first
            directory below the glob's fixed prefix, as torchvision's `ImageFolder`; `forebay.index.PARENT` by the
            directory each file sits in. `None`: no fields.

    Local JPEG, PNG and AVIF files also get `width` and `height` columns, read from each file's header, so batches
    report the crop box and flip each sample drew (`batch["crop"]`, `batch["flip"]`). Remote files, and folders
    with an image whose header is not read (such as WebP), get none.
        out: Where to write the manifest for `http(s)://` datasets. `None`: in the dataset.
        endpoint: An S3 endpoint override (e.g. MinIO). `None`: the default.

    Returns:
        An `Indexed`: the indexed data as `.dataset`, ready for `forebay.Plan`, and the manifest version written as
        `.manifest_path`.

    Raises:
        ValueError: No files matched, `files` is not a glob / list file / list, `label` is a path that does
            not match `path`, or a `.npy` file is not an array of the first file's dtype and row shape,
            little-endian and in C order (`.npy` files are indexed as their arrays' data, as
            [`forebay.index.table`][forebay.index.table] indexes them).
    """
    paths = _paths(files, endpoint)
    if not paths:
        raise ValueError(f"no files from {files!r}")
    rows: dict[str, list[Any]] = {column: paths}
    # (Video files: index_table writes their media indexes, under DATASET/_forebay_media/.)
    if path is not None:
        canon = [canonical(p) for p in paths]
        glob = isinstance(files, str) and any(c in files for c in "*?[")
        # (a local glob in `/` form first: its fixed part ends at a separator, whatever the platform's)
        root = (canonical(glob_root(files if "://" in files else files.replace(os.sep, "/"))) + "/"
                if glob and isinstance(files, str) else common_dir(canon))
        rows.update(path.columns(canon, root.rstrip("/") + "/" if root else ""))
    return _index_table(dataset_uri, rows, files={column: File()}, out=out, endpoint=endpoint,
                        categories=path.categories() if path is not None else ())


VIDEO_EXT = (".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".avif", ".webp", ".tif", ".tiff", ".jp2", ".j2k", ".j2c")


def _image_sizes(paths: Sequence[str]) -> list[tuple[int, int]] | None:
    """(width, height) of each local image from its header, or `None` if any cannot be read (no partial columns).

    Warns, naming the first few, when any header cannot be read.

    The first 64 KiB holds the header of almost every file (a JPEG's frame header follows its EXIF and ICC
    segments); a file whose header lies further in is read whole. Threads: the parser releases the GIL."""
    from concurrent.futures import ThreadPoolExecutor

    from forebay import _forebay

    def one(p: str) -> tuple[int, int] | None:
        try:
            with open(p, "rb") as f:
                head = f.read(1 << 16)
                try:
                    return _forebay.image_size(head)
                except ValueError:
                    return _forebay.image_size(head + f.read())
        except (OSError, ValueError):
            return None

    with ThreadPoolExecutor(max_workers=min(32, (os.cpu_count() or 4) * 2)) as ex:
        sizes = list(ex.map(one, paths, chunksize=64))
    bad = [p for p, s in zip(paths, sizes) if s is None]
    if bad:
        warnings.warn(f"forebay.index: {len(bad)} of {len(paths)} images have no readable header "
                      f"({', '.join(bad[:3])}{', ...' if len(bad) > 3 else ''}), so the manifest records no "
                      "width and height; fix or remove them and index again to record the sizes",
                      skip_file_prefixes=(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),))
        return None
    return [s for s in sizes if s is not None]


def _media_indexes(dataset_uri: str, paths: Sequence[str], column: str = "media") -> dict[str, list[Any]]:
    """Media facts of local video files.

    Columns `media_index` (sidecar index files under `DATASET/_forebay_media`), `duration`, `fps`,
    `frames`, `width`, `height`, `video_codec`.
    """
    from forebay import _forebay

    d = os.path.join(dataset_uri, "_forebay_media")
    os.makedirs(d, exist_ok=True)
    cols: dict[str, list[Any]] = {"media_index": [], "duration": [], "fps": [], "frames": [], "width": [], "height": [], "video_codec": []}
    for p in paths:
        index, s = _forebay.ingest(p)
        # Named by content: a file under a name is never rewritten with other bytes, so every manifest
        # version keeps the indexes it was built with (an index written again for reordered or changed videos
        # gets names of its own; identical indexes share a file).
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


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("files", help="glob, .txt list of paths / URLs, or a .csv / .parquet / .jsonl table with --file-col")
    ap.add_argument("--column", default="image")
    ap.add_argument("--path", default=None, help="a path template ('{class}/**'), or image-folder / parent")
    ap.add_argument("--label", default=None, help="the template field to label by")
    ap.add_argument("--file-col", action="append", default=[], help="table mode: columns holding paths")
    ap.add_argument("--out", default=None)
    ap.add_argument("--endpoint", default=None)
    a = ap.parse_args(argv)
    if a.file_col:
        out = index_table(a.dataset, a.files, {c: File() for c in a.file_col}, out=a.out, endpoint=a.endpoint)
    else:
        presets = {"image-folder": IMAGE_FOLDER, "parent": PARENT}
        tpl = presets.get(a.path) if a.path in presets else (Template(a.path, label=a.label) if a.path else None)
        out = index_files(a.dataset, a.files, a.column, tpl, a.out, a.endpoint)
    print(f"manifest: {out.manifest_path} ({out.rows} rows)")


if __name__ == "__main__":
    main()
