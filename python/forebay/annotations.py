r"""Annotations: attributes you sample over, stored beside a dataset and bound to its version.

```python
# a new version of annotation set "labels"
ann = forebay.annotations.annotate(ds, "labels")
# columns parsed from the row key (a path)
ann.from_paths(r"/(?P<subject>\d+)/(?P<take>\w+)\.mp4")
ann.from_table(
    "meta.csv",
    on="path",
    columns={
        "split": forebay.annotations.Category(),
        "quality": forebay.annotations.Numeric(),
    },
)
ann.from_table(
    "expr.csv",
    on="path",
    start="t0",
    end="t1",
    columns={"expression": forebay.annotations.Category()},
)
# computed from attributes already present
ann.derive("superclass", lambda a: a["label"] // 50)
ann.commit()  # a new manifest version holding annotations/labels/v1

# every committed set (latest versions) as numpy arrays per row
attrs = forebay.attributes(ds)
```

Each set is keyed on a stable row key (default: the `source` column, a path; else `id`), and records
a fingerprint of the keys in row order. A set lives in the dataset's manifest: committing one
publishes a new manifest version (a penstock) that holds it as tables under
`annotations/<name>/v<N>/`, beside the rows it annotates and in their order, so it does not repeat
the keys. A new version of the dataset (an index again, a prime) carries the sets over; where its
rows differ, a carried set keeps its keys, re-joins by them when loaded, and fails loudly when keys
are missing or ambiguous. Each manifest version holds the newest version of each set; older set
versions stay in the manifest versions that held them.

Kinds: `Category` (values -> int codes, names kept), `Numeric` (float64), `Tags` (several categories
per row, e.g. the classes in an image), `Intervals` (time ranges in seconds with their own
attributes; stored separately, used by `Clips(within=)`; regions of images, used by
`Rows(within=)`). Sets are Arrow tables, read and written without extra dependencies; `from_table`
reads `.csv` and `.arrow` files too, and `.parquet` with pyarrow.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import warnings
from collections.abc import Callable, Hashable, Iterable, KeysView, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Self, TypeAlias, overload

import numpy as np

from forebay import _table
from forebay._inputs import reading
from forebay._typing import JSON, I32, ArrowStream, NDArray
from forebay.options import AttrKind, Match

if TYPE_CHECKING:
    from forebay import Dataset, Pack


#: What annotations attach to.
_Ds: TypeAlias = "Dataset | Pack"


@dataclass(frozen=True)
class Category:
    """Declare an annotation column of discrete values, such as a species or a split."""


@dataclass(frozen=True)
class Numeric:
    """Declare an annotation column of numbers. Missing values are NaN."""


@dataclass(frozen=True)
class Tags:
    """Declare an annotation column with several categories per row.

    Args:
        sep: The separator between tags, when a row's tags are given as one string."""

    sep: str = ","


ColumnKind: TypeAlias = Category | Numeric | Tags
"""A column's declared kind."""
TableLike: TypeAlias = "str | ArrowStream | Mapping[str, Sequence[Any]]"
"""What `from_table` reads: a path (.csv / .parquet / .arrow), any table with the Arrow stream
interface (pyarrow, pandas, polars, DuckDB, ...) or a dict of lists."""


def _kind_of(k: ColumnKind) -> AttrKind:
    """The AttrKind of a column declaration (annotations.Category() / Numeric() / Tags())."""
    m = {Category: AttrKind.CATEGORY, Numeric: AttrKind.NUMERIC, Tags: AttrKind.TAGS}.get(type(k))
    if m is None:
        raise TypeError(
            "annotation column kind: expected forebay.annotations.Category(), "
            "forebay.annotations.Numeric() or forebay.annotations.Tags() "
            f"(got {k!r})"
        )
    return m


def _endpoint(ds: _Ds) -> str | None:
    return getattr(ds, "endpoint", None)


def _manifest_scalars(ds: _Ds, text: bool = True) -> _table.Table:
    """The scalar columns of a dataset's current forebay manifest, as a table in row order.

    For datasets that are not Lance, e.g. tar shards indexed by forebay.index.shards. text=False
    leaves out the high-cardinality strings kept in text.arrow (captions, paths).
    """
    from forebay import _manifest as M

    return _version_scalars(
        M.manifest_path(ds._root.rstrip("/") + "/_forebay", _endpoint(ds)), _endpoint(ds), text
    )


def _version_scalars(version: str, endpoint: str | None, text: bool = True) -> _table.Table:
    """The scalar columns of one manifest version (a penstock), as a table in row order."""
    from forebay import _manifest as M

    # rows.arrow may store int64 as int32: keep each column's written dtype
    meta = M.read_meta(version, endpoint)
    tbl = M.widen_rows(_table.read(version + "/rows.arrow", endpoint), [], meta["dtypes"])
    M.shape_lists(tbl, meta["kinds"])
    located = set(M.locator_columns(meta["blob_columns"]))
    out = _table.Table({c: v for c, v in tbl.items() if c not in located and c != "_row"})
    if text:
        t = M.read_text_table(version, endpoint)
        if t is not None:
            out.update(t)
    return out


def _manifest_version(ds: _Ds) -> int:
    from forebay import _manifest as M

    try:
        return int(
            M.read_meta(ds._root.rstrip("/") + "/_forebay", _endpoint(ds))["dataset_version"]
        )
    except (FileNotFoundError, ValueError):
        return 0


def row_keys(ds: _Ds, key: str | None = None) -> tuple[str, list[str | int]]:
    """Return the keys that identify a dataset's rows.

    Args:
        ds: The dataset or pack.
        key: The column to use. `None` uses `source` (the file path), or else `id`.

    Returns:
        `(column, keys)`, with the keys in row order.

    Raises:
        ValueError: The dataset has no such column."""
    t = _manifest_scalars(ds)
    names = list(t)

    def get(c: str) -> list[str | int]:
        keys: list[str | int] = _table.tolist(t[c])
        return keys

    col = key or ("source" if "source" in names else "id" if "id" in names else None)
    if col is None or col not in names:
        raise ValueError(f"no row key column (tried {key or 'source, id'}); pass key=")
    return col, get(col)


def _fingerprint(keys: Iterable[object]) -> str:
    h = hashlib.sha256()
    for k in keys:
        h.update(str(k).encode())
        h.update(b"\0")
    return h.hexdigest()[:32]


def _sort_key(v: Hashable) -> tuple[int, Any]:
    """Numbers first, in numeric order, then everything else by its text."""
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return (0, float(v))
    return (1, str(v))


def _codes(
    values: Sequence[Hashable | None], classes: Sequence[Hashable] | None = None
) -> tuple[I32, list[Hashable]]:
    """(int32 codes, names) of categorical values; None/NaN -> -1.

    `classes`: the names in code order, when the dataset records them.

    Codes follow the sorted names, not the order the rows happen to be in, so a dataset and its
    primed dataset (or a re-ingest in another order) code the same values the same way, and string
    class names get the indices torchvision's ImageFolder gives them."""
    if classes is None:
        present = {v for v in values if not (v is None or (isinstance(v, float) and np.isnan(v)))}
        names = sorted(present, key=_sort_key)
    else:
        names = list(classes)
    index = {n: i for i, n in enumerate(names)}
    out = np.fromiter((-1 if v not in index else index[v] for v in values), np.int32, len(values))
    return out, names


@dataclass
class Annotator:
    """Collects the columns of an annotation set.

    [`annotate`][forebay.annotations.annotate] returns one.
    Add columns with the methods below. Nothing is stored until you call `commit()`.

    Args:
        dataset: The dataset or pack.
        name: The name of the set.
        key: The dataset column that identifies rows. `None` uses `source`, or else `id`.
        columns: The columns so far, filled in by the methods.
        intervals: The annotated spans so far, filled in by `from_table(start=, end=)`.
        interval_kinds: The kind of each span column.

    Raises:
        ValueError: The dataset is read-only, or two rows have the same key."""

    dataset: _Ds
    name: str
    key: str | None = None
    columns: dict[str, tuple[AttrKind, list[Any]]] = field(default_factory=dict)
    intervals: list[tuple[int, float, float, dict[str, Any]]] = field(default_factory=list)
    interval_kinds: dict[str, AttrKind] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.dataset._root.startswith(("http://", "https://")):
            raise ValueError(
                f"{self.dataset._root}: read-only (http): annotate a local or "
                "s3:// copy of the manifest"
            )
        self.key, self.keys = row_keys(self.dataset, self.key)
        self.index = {k: i for i, k in enumerate(self.keys)}
        if len(self.index) != len(self.keys):
            raise ValueError(
                f"row key column {self.key!r} has duplicate values: pass a unique key="
            )
        # Set when indexed from Lance; sets still match by row-key fingerprint.
        self.version = _manifest_version(self.dataset)

    def _rows_of(self, on_values: Sequence[Any], how: Match = Match.EXACT) -> tuple[NDArray, int]:
        rows = np.full(len(on_values), -1, np.int64)
        miss = 0
        for i, v in enumerate(on_values):
            r = self.index.get(v)
            if r is None and how is Match.BASENAME:
                r = self._basename().get(os.path.basename(str(v)))
            if r is None:
                miss += 1
            else:
                rows[i] = r
        return rows, miss

    def _basename(self) -> dict[str, int]:
        if not hasattr(self, "_bn"):
            bn: dict[str, int] = {}
            for i, k in enumerate(self.keys):
                bn.setdefault(os.path.basename(str(k)), i)
            self._bn = bn
        return self._bn

    def _set(self, name: str, kind: ColumnKind, values: Iterable[Any]) -> None:
        if name in self.columns:
            raise ValueError(f"column {name!r} given twice")
        self.columns[name] = (_kind_of(kind), list(values))

    def from_paths(self, pattern: str, kinds: Mapping[str, ColumnKind] | None = None) -> Self:
        """Read columns from each row's file path, with a regular expression.

        ```python
        # For /data/images/cat/001.jpg, animal is "cat".
        ann.from_paths(r"/(?P<animal>[a-z]+)/[0-9]+[.]jpg$")
        ```

        A row whose path does not match gets no value.

        Args:
            pattern: A regular expression. Each named group becomes a column.
            kinds: The kind of each column that is not a `Category`.

        Returns:
            This annotator.

        Raises:
            ValueError: The pattern has no named groups."""
        rx = re.compile(pattern)
        groups = list(rx.groupindex)
        if not groups:
            raise ValueError("from_paths needs named groups, e.g. r'/(?P<subject>\\d+)/'")
        vals: dict[str, list[Any]] = {g: [] for g in groups}
        for k in self.keys:
            m = rx.search(str(k))
            for g in groups:
                vals[g].append(m.group(g) if m else None)
        for g in groups:
            kind = (kinds or {}).get(g, Category())
            v = vals[g]
            if isinstance(kind, Numeric):
                v = [float(x) if x is not None else float("nan") for x in v]
            self._set(g, kind, v)
        return self

    def from_table(
        self,
        table: TableLike,
        on: str,
        columns: Mapping[str, ColumnKind] | None = None,
        start: str | None = None,
        end: str | None = None,
        match: Match = Match.EXACT,
        box: str | None = None,
    ) -> Self:
        """Add columns from a table, such as a CSV file, matched to the dataset's rows by a key.

        ```python
        ann.from_table("meta.csv", on="path")  # one row per file
        # several spans per video
        ann.from_table("actions.csv", on="video", start="t0", end="t1")
        ```

        With `start` and `end`, each row of the table annotates a span of a video or recording:
        sample the spans with `Plan(units=forebay.Clips(within=name))`. With `box`, each row of the
        table annotates a region of an image, the box in its columns `<box>_x0`, `<box>_y0`,
        `<box>_x1`, `<box>_y1` (source pixels): sample the regions with
        `Plan(units=forebay.Rows(within=name))` and crop to the box with
        [`forebay.CropBox(box)`][forebay.CropBox].

        Args:
            table: A `.csv`, `.tsv`, `.parquet` or `.arrow` file, a pyarrow table, a pandas
                DataFrame or a dict of lists.
            on: The table's column that holds the key.
            columns: The columns to add and their kinds. `None` adds all of them, as `Numeric` for
                numbers and `Category` for strings.
            start: The column with the start of each span, in seconds.
            end: The column with the end of each span, in seconds.
            match: How to compare keys. `Match.BASENAME` compares only file names.
            box: The name of the box of each region (a set of regions, not spans).

        Returns:
            This annotator.

        Raises:
            ValueError: `on` is not a column, a column is added twice, only one of `start` and `end`
                is given, `box` is combined with them, or a box column is missing.
            TypeError: `match` is not a `forebay.options.Match`, or the table has an unsupported
                type."""
        t = _read_table(table)
        if on not in t:
            raise ValueError(f"table has no column {on!r}")
        rows, miss = self._rows_of(t[on], Match.of(match, "from_table(match=)"))
        if miss:
            warnings.warn(
                f"from_table: {miss} of {len(rows)} table rows match no dataset row (ignored)",
                stacklevel=2,
            )
        skip = {on, start, end}
        cols: Mapping[str, ColumnKind] = columns or {
            c: (Numeric() if _numeric(t[c]) else Category()) for c in t if c not in skip
        }
        if box is not None:
            from forebay.units import box_columns

            if start is not None or end is not None:
                raise ValueError("from_table: a region set (box=) has no start= or end=")
            missing = [c for c in box_columns(box) if c not in t]
            if missing:
                raise ValueError(f"from_table(box={box!r}): the table has no column {missing[0]!r}")
            for c, k in cols.items():
                self.interval_kinds[c] = _kind_of(k)
            for i, r in enumerate(rows):
                # A region is a span of no time.
                if r >= 0:
                    self.intervals.append((int(r), 0.0, 0.0, {c: t[c][i] for c in cols}))
            return self
        if start is not None or end is not None:
            if start is None or end is None:
                raise ValueError("intervals need both start= and end=")
            for c, k in cols.items():
                self.interval_kinds[c] = _kind_of(k)
            for i, r in enumerate(rows):
                if r < 0:
                    continue
                a, b = float(t[start][i]), float(t[end][i])
                if not b > a:
                    continue
                self.intervals.append((int(r), a, b, {c: t[c][i] for c in cols}))
            return self
        n = len(self.keys)
        for c, kind in cols.items():
            v: list[Any]
            if isinstance(kind, Numeric):
                v = [float("nan")] * n
            else:
                v = [None] * n
            for i, r in enumerate(rows):
                if r >= 0:
                    x = t[c][i]
                    if isinstance(kind, Tags) and isinstance(x, str):
                        v[r] = [s.strip() for s in x.split(kind.sep) if s.strip()]
                    elif isinstance(kind, Numeric) and x is not None:
                        v[r] = float(x)
                    else:
                        v[r] = x
            self._set(c, kind, v)
        return self

    def from_coco(self, json_path: str | os.PathLike[str], prefix: str = "") -> Self:
        """Add columns from a COCO instances JSON.

        Per image: `objects` (`Tags`: the category names present) and `n_objects` (`Numeric`).
        Images are matched to rows by file name (`prefix` + file_name, else basename).

        Args:
            json_path: The COCO instances JSON file.
            prefix: Prepended to each image's `file_name` before matching.

        Returns:
            This annotator.
        """
        with open(json_path) as f:
            coco = json.load(f)
        cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
        per: dict[int, list[str]] = {}
        for a in coco.get("annotations", []):
            per.setdefault(a["image_id"], []).append(
                cats.get(a["category_id"], str(a["category_id"]))
            )
        files: list[str] = []
        objs: list[list[str]] = []
        counts: list[float] = []
        for im in coco.get("images", []):
            files.append(prefix + im["file_name"])
            o = per.get(im["id"], [])
            objs.append(sorted(set(o)))
            counts.append(float(len(o)))
        return self.from_table(
            {"file": files, "objects": objs, "n_objects": counts},
            on="file",
            columns={"objects": Tags(), "n_objects": Numeric()},
            match=Match.BASENAME,
        )

    def from_label_studio(
        self, json_path: str | os.PathLike[str], data_key: str | None = None
    ) -> Self:
        """Add columns from a Label Studio JSON export.

        Choices become a `Category`, or `Tags` if several can be chosen. Labels of rectangles and
        polygons become `Tags`. Labels on a timeline become spans.

        Args:
            json_path: The export file.
            data_key: The entry of each task's `data` that holds the file name. `None` uses the
                first.

        Returns:
            This annotator."""
        with open(json_path) as f:
            tasks = json.load(f)
        cols: dict[str, dict[int, list[str]]] = {}
        files: list[str] = []
        ints: dict[str, list[Any]] = {"file": [], "start": [], "end": [], "label": []}
        for t in tasks:
            data = t.get("data", {})
            src = data.get(data_key) if data_key else next(iter(data.values()), None)
            name = os.path.basename(str(src or "")).split("?")[0]
            files.append(name)
            row: dict[str, list[str]] = {}
            anns = t.get("annotations") or t.get("completions") or []
            for r in anns[0].get("result", []) if anns else []:
                v, ctl = r.get("value", {}), r.get("from_name", "label")
                if r.get("type") == "choices":
                    row.setdefault(ctl, []).extend(v.get("choices", []))
                elif r.get("type") in (
                    "rectanglelabels",
                    "polygonlabels",
                    "keypointlabels",
                    "brushlabels",
                ):
                    key = next((k for k in v if k.endswith("labels")), None)
                    row.setdefault(ctl, []).extend(v.get(key, []) if key else [])
                elif r.get("type") == "labels" and "start" in v and "end" in v:
                    for lab in v.get("labels", []):
                        ints["file"].append(name)
                        ints["start"].append(float(v["start"]))
                        ints["end"].append(float(v["end"]))
                        ints["label"].append(lab)
            for ctl, vals in row.items():
                cols.setdefault(ctl, {})[len(files) - 1] = vals
        table: dict[str, list[Any]] = {"file": files}
        kinds: dict[str, ColumnKind] = {}
        for ctl, m in cols.items():
            multi = any(len(set(v)) > 1 for v in m.values())
            table[ctl] = [
                sorted(set(m[i])) if multi else (m[i][0] if m.get(i) else None) if i in m else None
                for i in range(len(files))
            ]
            kinds[ctl] = Tags() if multi else Category()
        if kinds:
            self.from_table(table, on="file", columns=kinds, match=Match.BASENAME)
        if ints["file"]:
            self.from_table(
                ints,
                on="file",
                start="start",
                end="end",
                columns={"label": Category()},
                match=Match.BASENAME,
            )
        return self

    def from_cvat_video(self, xml_path: str | os.PathLike[str], file: str, fps: float) -> Self:
        """Add intervals from a "CVAT for video 1.1" XML for one video.

        Each track becomes intervals of its label while visible (`outside=0`), and frame `<tag>`s
        become intervals over runs of consecutive frames.

        Args:
            xml_path: The XML file.
            file: The video's file name, matched to rows by basename.
            fps: The video's frame rate, to convert frames to seconds.

        Returns:
            This annotator.
        """
        import xml.etree.ElementTree as ET

        root = ET.parse(xml_path).getroot()
        ints: dict[str, list[Any]] = {"file": [], "start": [], "end": [], "label": []}

        def add(label: str | None, f0: int, f1: int) -> None:
            ints["file"].append(file)
            ints["start"].append(f0 / fps)
            ints["end"].append((f1 + 1) / fps)
            ints["label"].append(label)

        for tr in root.iter("track"):
            label = tr.get("label")
            frames = sorted(int(b.attrib["frame"]) for b in tr if b.get("outside", "0") == "0")
            if frames:
                a = prev = frames[0]
                for f in frames[1:]:
                    if f != prev + 1:
                        add(label, a, prev)
                        a = f
                    prev = f
                add(label, a, prev)
        tags: dict[str | None, list[int]] = {}
        for tg in root.iter("tag"):
            tags.setdefault(tg.get("label"), []).append(int(tg.attrib["frame"]))
        for label, frames in tags.items():
            frames = sorted(frames)
            a = prev = frames[0]
            for f in frames[1:]:
                if f != prev + 1:
                    add(label, a, prev)
                    a = f
                prev = f
            add(label, a, prev)
        if ints["file"]:
            self.from_table(
                ints,
                on="file",
                start="start",
                end="end",
                columns={"label": Category()},
                match=Match.BASENAME,
            )
        return self

    def derive(
        self,
        name: str,
        fn: Callable[[dict[str, NDArray]], NDArray | Sequence[Any]],
        kind: ColumnKind | None = None,
    ) -> Self:
        """Compute a column from the others.

        ```python
        ann.derive("tier", lambda a: np.where(a["quality"] > 0.5, "high", "low"))
        ```

        Args:
            name: The name of the new column.
            fn: A function that takes a dict of NumPy arrays and returns one value per row. The dict
                holds this set's columns and those of the dataset's other sets.
            kind: The kind of the column. `None` uses `Numeric` for floats, and `Category`
                otherwise.

        Returns:
            This annotator.

        Raises:
            ValueError: `fn` returns the wrong number of values."""
        attrs = attributes(self.dataset, include=False)
        for c, (k, col) in self.columns.items():
            attrs[c] = _as_array(k, col)[0]
        v = np.asarray(fn(attrs))
        if len(v) != len(self.keys):
            raise ValueError(f"derive({name!r}): {len(v)} values for {len(self.keys)} rows")
        kind = kind or (Numeric() if v.dtype.kind == "f" else Category())
        self._set(name, kind, v.tolist())
        return self

    def commit(self) -> str:
        """Store the annotations as the set's new version. It replaces the previous one.

        Returns:
            Where the version is stored."""
        from forebay import _manifest as M

        ep = _endpoint(self.dataset)
        version = max(list_annotations(self.dataset).get(self.name, [0])) + 1
        arrays: dict[str, NDArray] = {}
        kinds: dict[str, AttrKind] = {}
        names: dict[str, list[Any]] = {}
        # Set in __post_init__.
        assert self.key is not None
        for c, (k, v) in self.columns.items():
            a, nm = _as_array(k, v)
            arrays[c] = a
            kinds[c] = k
            if nm is not None:
                names[c] = nm
        prefix = f"{SETS}{self.name}/v{version}/"
        members = {
            prefix + "rows.arrow": _table.encode(
                dict(arrays) or {"_row": np.arange(len(self.keys))}
            )
        }
        inames: dict[str, list[Any]] = {}
        if self.intervals:
            it: dict[str, Any] = {
                "row": [r for r, _, _, _ in self.intervals],
                "start": [a for _, a, _, _ in self.intervals],
                "end": [b for _, _, b, _ in self.intervals],
            }
            for c, k in self.interval_kinds.items():
                vals = [x[c] for _, _, _, x in self.intervals]
                if k is AttrKind.NUMERIC:
                    it[c] = np.asarray(vals, float)
                else:
                    codes, nm = _codes(vals)
                    it[c] = codes
                    inames[c] = nm
            it["row"] = np.asarray(it["row"], np.int64)
            it["start"], it["end"] = np.asarray(it["start"], float), np.asarray(it["end"], float)
            members[prefix + "intervals.arrow"] = _table.encode(it)
        meta: JSON = {
            "format": 1,
            "name": self.name,
            "version": version,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "dataset": self.dataset._root,
            "dataset_version": self.version,
            "key": self.key,
            "rows": len(self.keys),
            "fingerprint": _fingerprint(self.keys),
            "columns": {c: k.value for c, k in kinds.items()},
            "names": names,
            "interval_columns": {c: k.value for c, k in self.interval_kinds.items()},
            "interval_names": inames,
            "intervals": len(self.intervals),
        }
        members.update({prefix + n: b for n, b in _set_meta_tables(meta).items()})
        out = M.amend(
            self.dataset._root.rstrip("/") + "/_forebay",
            members,
            ep,
            remove=[f"{SETS}{self.name}/"],
        )
        return f"{out}/{prefix.rstrip('/')}"


#: A version's annotation sets: annotations/<name>/v<N>/{rows,columns,meta[,intervals]}.arrow.
SETS = "annotations/"
_SET_SCALARS = (
    "format",
    "name",
    "version",
    "created",
    "dataset",
    "dataset_version",
    "key",
    "rows",
    "fingerprint",
    "intervals",
)


def _set_meta_tables(meta: Mapping[str, Any]) -> dict[str, bytes]:
    """A set version's metadata as Arrow tables: `{"columns.arrow": ..., "meta.arrow": ...}`.

    `columns.arrow` has one row per attribute (its kind, whether it is an interval column, its
    category names); `meta.arrow` has one row (name, version, key column, rows, key fingerprint,
    ...)."""
    cols: list[tuple[str, str, bool, list[Any]]] = []
    for c, k in meta["columns"].items():
        cols.append((c, k, False, list(meta["names"].get(c, []))))
    for c, k in meta["interval_columns"].items():
        cols.append((c, k, True, list(meta["interval_names"].get(c, []))))
    numeric = [
        bool(n) and all(isinstance(x, (int, np.integer)) and not isinstance(x, bool) for x in n)
        for _, _, _, n in cols
    ]
    one = {k: meta[k] for k in _SET_SCALARS}
    return {
        "columns.arrow": _table.encode(
            {
                "name": [c for c, _, _, _ in cols],
                "kind": [k for _, k, _, _ in cols],
                "interval": np.asarray([i for _, _, i, _ in cols], bool),
                "names_are_ints": np.asarray(numeric, bool),
                "names": [[str(x) for x in n] for _, _, _, n in cols],
            }
        ),
        "meta.arrow": _table.encode(
            {
                k: (
                    np.asarray([v], np.int64)
                    if isinstance(v, (int, np.integer)) and not isinstance(v, bool)
                    else [None if v is None else str(v)]
                )
                for k, v in one.items()
            }
        ),
    }


def _read_set_meta(d: str, ep: str | None) -> JSON:
    """A set version's metadata (`_set_meta_tables`' inverse), as the dict the readers use."""
    m = _table.read(f"{d}/meta.arrow", ep)
    meta: JSON = {k: _table.tolist(v)[0] for k, v in m.items()}
    meta.update(columns={}, names={}, interval_columns={}, interval_names={})
    c = _table.read(f"{d}/columns.arrow", ep)
    names = _table.tolist(c["names"])
    for i, (n, k) in enumerate(zip(_table.tolist(c["name"]), _table.tolist(c["kind"]))):
        nm = [int(x) for x in names[i]] if bool(c["names_are_ints"][i]) else list(names[i])
        if bool(c["interval"][i]):
            meta["interval_columns"][n] = k
            if nm:
                meta["interval_names"][n] = nm
        else:
            meta["columns"][n] = k
            if nm:
                meta["names"][n] = nm
    return meta


def _numeric(col: Sequence[Any]) -> bool:
    return all(isinstance(x, (int, float)) or x is None for x in col[:1000]) and any(
        isinstance(x, (int, float)) for x in col[:1000]
    )


def _as_array(kind: AttrKind, values: Sequence[Any]) -> tuple[NDArray, list[Any] | None]:
    """(numpy array, category names or None) of one column."""
    if kind is AttrKind.NUMERIC:
        return np.asarray(values, float), None
    if kind is AttrKind.TAGS:
        flat = sorted(
            {t for v in values if v for t in (v if isinstance(v, (list, tuple)) else [v])}, key=str
        )
        idx = {t: i for i, t in enumerate(flat)}
        arr = np.empty(len(values), object)
        for i, v in enumerate(values):
            arr[i] = np.asarray(
                [idx[t] for t in (v if isinstance(v, (list, tuple)) else [v])] if v else [],
                np.int32,
            )
        return arr, [str(t) for t in flat]
    codes, names = _codes(values)
    return codes, [n if isinstance(n, (int, float, str)) else str(n) for n in names]


def _read_table(t: TableLike) -> dict[str, list[Any]]:
    """A dict of column lists.

    From a path (.csv, .tsv, .arrow / .feather; .parquet with pyarrow), a dict, or any table with
    the Arrow stream interface (pyarrow, pandas, polars, DuckDB)."""
    # A masked array's masked values arrive as None.
    if isinstance(t, dict):
        return {
            k: v.tolist() if isinstance(v, np.ma.MaskedArray) else list(v) for k, v in t.items()
        }
    if isinstance(t, str):
        ext = os.path.splitext(t)[1].lower()
        if ext in (".csv", ".tsv"):
            with reading(t, "CSV"):
                return _read_csv(t, "," if ext == ".csv" else "\t")
        if ext == ".parquet":
            try:
                import pyarrow.parquet as pq
            except ImportError as e:
                raise ImportError(
                    "reading .parquet needs pyarrow (pip install pyarrow); .csv and .arrow do not"
                ) from e
            with reading(t, "Parquet"):
                t = pq.read_table(t)
        else:
            with reading(t, "Arrow"):
                return {k: _table.tolist(v) for k, v in _table.read(t).items()}
    # Any Arrow table, read in Rust as a file is.
    if hasattr(t, "__arrow_c_stream__"):
        from forebay import _forebay

        raw = _forebay.arrow_stream(t)
        raw.pop(None)
        # pandas writes a non-default index as __index_level_N__ columns, not part of the table.
        return {
            str(k): _table.tolist(_table.from_tuple(v))
            for k, v in raw.items()
            if not re.fullmatch(r"__index_level_\d+__", str(k))
        }
    raise TypeError(
        "table: a path, a dict of lists, or a table with the Arrow stream interface "
        "(__arrow_c_stream__: pyarrow, pandas >= 2.2, polars, DuckDB, ...)"
    )


#: A cell that is a number, whose text the number gives back. An id such as 007 is text.
_INT = re.compile(r"-?(?:0|[1-9]\d*)")
_FLOAT = re.compile(r"-?(?:(?:0|[1-9]\d*)(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?|-?inf(?:inity)?|nan", re.I)


def _read_csv(path: str, delimiter: str = ",") -> dict[str, list[Any]]:
    """A CSV file's columns.

    A column whose every non-empty value is written as a number is numbers (int where all are
    integers), and anything else stays text. So do numbers with leading zeros, and integers that no
    64-bit number holds. Empty cells are None, and blank lines are skipped.

    Raises:
        ValueError: The file is empty, two columns have one name, or a row has more cells than the
            header."""
    import csv

    with open(path, newline="", encoding="utf-8-sig") as f:
        r = csv.reader(f, delimiter=delimiter)
        header = next(r, [])
        if not header:
            raise ValueError("it is empty")
        if twice := sorted({h for h in header if header.count(h) > 1}):
            raise ValueError(f"two columns are named {twice[0]!r}")
        cols: list[list[Any]] = [[] for _ in header]
        for row in r:
            if not row:
                continue
            if any(row[len(header) :]):
                raise ValueError(
                    f"line {r.line_num} has {len(row)} cells, and the header {len(header)}"
                )
            for i in range(len(header)):
                cols[i].append(row[i] if i < len(row) and row[i] != "" else None)

    def typed(col: list[Any]) -> list[Any]:
        present = [x.strip() for x in col if x is not None]
        ints = [int(x) for x in present if _INT.fullmatch(x)]
        whole = len(ints) == len(present)
        if not whole and not all(_FLOAT.fullmatch(x) for x in present):
            return col
        if any(abs(v) >= 1 << (63 if whole else 53) for v in ints):
            return col
        it = iter(ints if whole else [float(x) for x in present])
        return [None if x is None else next(it) for x in col]

    return {h: typed(c) for h, c in zip(header, cols)}


def _set_versions(ds: _Ds) -> dict[str, dict[int, str]]:
    """`{set name: {set version: the newest manifest version (penstock) holding it}}`.

    Covers every manifest version."""
    from forebay import _forebay
    from forebay import _manifest as M

    base = ds._root.rstrip("/") + "/_forebay"
    ep = _endpoint(ds)
    out: dict[str, dict[int, str]] = {}
    for v in M.versions(base, ep):
        pen = M.version_path(base, v)
        for name, _, _, _ in _forebay.penstock_index(pen, ep):
            parts = name.split("/")
            if (
                len(parts) == 4
                and parts[0] + "/" == SETS
                and parts[3] == "meta.arrow"
                and parts[2][1:].isdigit()
            ):
                # Later versions overwrite earlier ones.
                out.setdefault(parts[1], {})[int(parts[2][1:])] = pen
    return out


def set_sizes(ds: _Ds, column: str) -> tuple[NDArray, NDArray] | None:
    """Each row's `(width, height)` of image column `column`, when an annotation set defines them.

    The sizes are int64 arrays.

    The set's columns are found as the engines find a column's sizes (`<column>_width` and
    `<column>_height`, else `width` and `height`). `None` when no set defines them. The manifest's
    own size columns are read by the image engine itself, per row."""
    from forebay import _forebay

    ep = _endpoint(ds)
    held = {} if ds._root.startswith(("http://", "https://")) else _set_versions(ds)
    for name, versions in held.items():
        v = max(versions)
        if _forebay.size_columns(
            column, list(_read_set_meta(f"{versions[v]}/{SETS}{name}/v{v}", ep)["columns"])
        ):
            a = attributes(ds)
            names = _forebay.size_columns(column, list(a.keys()))
            return (
                None
                if names is None
                else (np.asarray(a[names[0]], np.int64), np.asarray(a[names[1]], np.int64))
            )
    return None


def carried(version: str, endpoint: str | None, columns: Mapping[str, Any]) -> dict[str, bytes]:
    """The kind corrections and annotation sets of manifest `version`, as tables for a new version.

    `columns` are the new version's scalar columns. A set stored in row order whose keys are the new
    rows' keys, in the same order, is copied as it is. Any other set gets its keys added (the old
    version's key column), so it re-joins by key when it is loaded: a re-index that adds or reorders
    rows, or a primed copy of the dataset.

    Returns:
        `{table name: bytes}`, to add to the new version's penstock."""
    from forebay import _forebay
    from forebay import _manifest as M

    names = [n for n, _, _, _ in _forebay.penstock_index(version, endpoint)]
    out: dict[str, bytes] = {}
    if M.KINDS_FILE in names:
        out[M.KINDS_FILE] = _table.get(f"{version}/{M.KINDS_FILE}", endpoint)
    sets = sorted(
        {n.rsplit("/", 1)[0] for n in names if n.startswith(SETS) and n.endswith("/meta.arrow")}
    )
    scalars: _table.Table | None = None
    for d in sets:
        members = [n for n in names if n.startswith(d + "/")]
        meta = _read_set_meta(f"{version}/{d}", endpoint)
        key = meta["key"]
        rows = _table.read(f"{version}/{d}/rows.arrow", endpoint)
        new = columns.get(key)
        keep_order = key in rows or (
            new is not None and _fingerprint(_table.tolist(new)) == meta["fingerprint"]
        )
        for n in members:
            if n == f"{d}/rows.arrow" and not keep_order:
                if scalars is None:
                    scalars = _version_scalars(version, endpoint)
                keys = _table.tolist(scalars[key])
                out[n] = _table.encode(
                    {
                        key: keys if all(isinstance(k, str) for k in keys) else np.asarray(keys),
                        **{c: v for c, v in rows.items() if c != "_row"},
                    }
                )
            else:
                out[n] = _table.get(f"{version}/{n}", endpoint)
    return out


def check_dataset(dataset: _Ds, where: str) -> _Ds:
    """Return `dataset`, checked to be a `forebay.Dataset` or a `forebay.Pack`.

    Args:
        dataset: What a caller passed.
        where: The function, for the message.

    Raises:
        TypeError: It is neither."""
    from forebay import Dataset, Pack

    if not isinstance(dataset, (Dataset, Pack)):
        raise TypeError(
            f"{where}: a forebay.Dataset or forebay.Pack, not {type(dataset).__name__} "
            "(open a directory as forebay.Dataset(dataset_dir))"
        )
    return dataset


def annotate(dataset: _Ds, name: str, key: str | None = None) -> Annotator:
    """Start a new set of annotations for a dataset, or a new version of one.

    ```python
    ann = forebay.annotations.annotate(ds, "reviews")
    ann.from_table("reviews.csv", on="path")
    ann.commit()

    plan = forebay.Plan(ds, global_batch_size=256, where="quality > 0.5")
    ```

    Annotations are columns stored next to the dataset, whose data does not change. Plans can filter
    and weight by them, and `Fields` delivers them. See [Annotations](../guides/annotations.md).

    Args:
        dataset: The dataset or pack.
        name: The name of the set. It may contain letters, digits, `_`, `.` and `-`.
        key: The dataset column that identifies rows. `None` uses `source` (the file path), or else
            `id`.

    Returns:
        An [`Annotator`][forebay.annotations.Annotator]. Add columns to it, then call `commit()`.

    Raises:
        ValueError: `name` contains another character."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError("annotation set names use letters, digits, _ . -")
    return Annotator(check_dataset(dataset, "forebay.annotations.annotate"), name, key)


def list_annotations(dataset: _Ds) -> dict[str, list[int]]:
    """List the annotation sets of a dataset.

    Args:
        dataset: The dataset or pack.

    Returns:
        The versions of each set, as `{name: [versions]}`. Always empty for a dataset read over
        HTTP."""
    if check_dataset(dataset, "forebay.annotations.list_annotations")._root.startswith(
        ("http://", "https://")
    ):
        # Read-only HTTP datasets have no annotation listing.
        return {}
    return {k: sorted(v) for k, v in sorted(_set_versions(dataset).items())}


@dataclass
class Attributes:
    """A dataset's columns and annotations, as NumPy arrays.

    [`forebay.attributes`][forebay.attributes] returns it.

    ```python
    attrs = forebay.attributes(ds)
    quality = attrs["quality"]  # one number per row
    # the name of row 0's category
    species = attrs.names["species"][attrs["species"][0]]
    ```

    Args:
        values: Each column's values, in row order.
        kinds: Each column's [`AttrKind`][forebay.options.AttrKind].
        names: The values that the codes of each category or tags column stand for.
        intervals: The annotated spans of each interval set.
        rows: The number of rows.
        stored: The dataset's own number and bool columns, in the types they were written with.
            Missing values are masked. In `values`, the same columns are float64, or codes for
            integer `label` and `*_id` columns."""

    values: dict[str, NDArray]
    kinds: dict[str, AttrKind]
    names: dict[str, list[Any]]
    intervals: dict[str, dict[str, Any]]
    rows: int
    stored: dict[str, NDArray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for c, k in self.kinds.items():
            AttrKind.of(k, f"Attributes.kinds[{c!r}]")

    def __getitem__(self, k: str) -> NDArray:
        return self.values[k]

    def __contains__(self, k: object) -> bool:
        return k in self.values

    def keys(self) -> KeysView[str]:
        """The attribute names."""
        return self.values.keys()

    def label(self, attr: str, code: int) -> Any:
        """The name of category code `code` of `attr`: a string, or an integer column's integer."""
        return self.names[attr][code]


def _listed_attributes(ds: _Ds) -> Attributes | None:
    """The `label` of a source without a manifest; None for a dataset with one.

    A pack's is each image's class number, from its index. A folder of videos' is each video's first
    sub-directory, from listing the folder."""
    from forebay import Pack, SourceKind, _forebay

    if isinstance(ds, Pack):
        index = _table.get(ds.pack_dir.rstrip("/") + "/images.idx", ds.endpoint)
        # (each image's u64 offset, u32 length and u32 label)
        label = np.frombuffer(index, "<u4").reshape(-1, 4)[:, 3].astype(np.int64)
        classes, codes = np.unique(label, return_inverse=True)
        return Attributes(
            {"label": codes.astype(np.int32)},
            {"label": AttrKind.CATEGORY},
            {"label": classes.tolist()},
            {},
            len(label),
            {"label": label},
        )
    if ds.kind is not SourceKind.FOLDER:
        return None
    data, names = _forebay.video_folder_labels(ds.dataset_dir, ds.endpoint, ds.region)
    videos = np.frombuffer(data, np.int64)
    return Attributes(
        {"label": videos}, {"label": AttrKind.CATEGORY}, {"label": names}, {}, len(videos)
    )


# (uri, "__builtin__") -> builtin attributes; (uri, set, version) -> a loaded set.
_CACHE: dict[tuple[object, ...], Any] = {}


def _manifest_stamp(ds: _Ds) -> tuple[object, ...] | None:
    """Return the identity of the manifest's current version; `None` without a manifest.

    A local penstock's identity is its size and modification time, a remote one's its name, size and
    identity tag. Every manifest write commits a new version, and a dataset written again at the
    same place has another penstock, so neither is served from the in-process cache."""
    from forebay import _manifest as M

    if "://" in ds._root and not ds._root.startswith("file://"):
        root, ep = ds._root.rstrip("/") + "/_forebay", _endpoint(ds)
        try:
            current = os.path.basename(M.manifest_path(root, ep))
            return next(
                (p, size, tag) for p, size, tag in _table.listing_stat(root, ep) if p == current
            )
        except (FileNotFoundError, OSError, StopIteration):
            return None
    try:
        # (the current version's penstock: a new commit is a new file)
        st = os.stat(M.manifest_path(os.path.join(ds._root.removeprefix("file://"), "_forebay")))
    except FileNotFoundError:
        return None
    return st.st_size, st.st_mtime_ns


_Builtin: TypeAlias = tuple[
    dict[str, NDArray], dict[str, AttrKind], dict[str, list[Any]], dict[str, NDArray]
]


def builtin_attributes(ds: _Ds) -> _Builtin:
    """The dataset's own scalar columns as attributes.

    Integer `label` / `class` columns are categories, and so are string columns declared categories
    (a path template's fields) or with at most half their values distinct; other numbers and bools
    are numeric. Blob columns, text columns and the row keys are skipped.

    Args:
        ds: The dataset or pack.

    Returns:
        `(values, kinds, names, stored)`: `stored` holds the number and bool attributes in the
        dtypes they were written with (see `Attributes.stored`).
    """
    ck = (ds._root, "__builtin__", _manifest_stamp(ds))
    if ck in _CACHE:
        cached: _Builtin = _CACHE[ck]
        return cached
    vals: dict[str, NDArray] = {}
    kinds: dict[str, AttrKind] = {}
    names: dict[str, list[Any]] = {}
    stored: dict[str, NDArray] = {}
    cols: dict[str, Any]
    from forebay import _manifest as M

    # Text columns are never attributes.
    mt = _manifest_scalars(ds, text=False)
    meta = M.read_meta(ds._root.rstrip("/") + "/_forebay", _endpoint(ds))
    declared, classes = set(meta["category_columns"]), meta["classes"]
    cols = {c: v for c, v in mt.items() if c != "source"}
    for c, col in cols.items():
        if isinstance(col, np.ndarray) and col.dtype.kind in "biuf" and c != "id":
            idlike = c in (
                "label",
                "class",
                "category",
                "speaker",
                "subject",
                "video",
                "episode",
                "task",
                "chapter",
                "source",
                "split",
                "fold",
            ) or c.endswith("_id")
            null = np.ma.getmaskarray(col)
            data = np.ma.getdata(col)
            if idlike and col.dtype.kind in "iu":
                uniq, inv = np.unique(data[~null], return_inverse=True)
                # A null codes as -1, like a missing string.
                codes = np.full(len(data), -1, np.int32)
                codes[~null] = inv
                vals[c], kinds[c] = codes, AttrKind.CATEGORY
                names[c] = [int(x) for x in uniq]
            else:
                vals[c], kinds[c] = np.where(null, np.nan, data.astype(float)), AttrKind.NUMERIC
            stored[c] = col
        elif isinstance(col, list) and all(x is None or isinstance(x, str) for x in col):
            # The same rule that keeps a string column out of text.arrow.
            if c in declared or not M.is_text_column(col):
                codes, nm = _codes(col, classes.get(c))
                vals[c], kinds[c], names[c] = codes, AttrKind.CATEGORY, nm
    _CACHE[ck] = (vals, kinds, names, stored)
    return vals, kinds, names, stored


@overload
def attributes(
    dataset: _Ds, sets: Mapping[str, int] | None = None, include: Literal[True] = True
) -> Attributes: ...


@overload
def attributes(
    dataset: _Ds, sets: Mapping[str, int] | None, include: Literal[False]
) -> dict[str, NDArray]: ...


@overload
def attributes(
    dataset: _Ds, sets: Mapping[str, int] | None = None, *, include: Literal[False]
) -> dict[str, NDArray]: ...


def attributes(
    dataset: _Ds, sets: Mapping[str, int] | None = None, include: bool = True
) -> Attributes | dict[str, NDArray]:
    """Every committed annotation set of a dataset, as numpy arrays aligned to its rows.

    Checks each set against the dataset (version, row-key fingerprint); re-joins by key if the
    dataset changed. A folder of videos (`SourceKind.FOLDER`) has one attribute, `label`: each
    video's first sub-directory.

    Args:
        dataset: The dataset or pack.
        sets: `{name: version}` to load. Sets not named load their latest version.
        include: `False` returns a plain dict of arrays instead of an `Attributes` (used while
            building).

    Returns:
        An `Attributes`, or a `dict` with `include=False`.

    Raises:
        ValueError: A set was built for another version of the dataset and keys are missing, or two
            sets define the same attribute.
    """
    from forebay import _manifest as M

    listed = _listed_attributes(check_dataset(dataset, "forebay.attributes"))
    if listed is not None:
        return listed if include else listed.values
    avail = {} if dataset._root.startswith(("http://", "https://")) else _set_versions(dataset)
    ep = _endpoint(dataset)
    current = M.manifest_path(dataset._root.rstrip("/") + "/_forebay", ep) if avail else ""
    bv, bk, bn, bs = builtin_attributes(dataset)
    vals, kinds, names = dict(bv), dict(bk), dict(bn)
    ivals: dict[str, dict[str, Any]] = {}
    builtin = set(bv)
    keys_cache: list[str | int] | None = None
    n_rows: int | None = None
    for name, held in sorted(avail.items()):
        v = (sets or {}).get(name, max(held))
        if v not in held:
            raise ValueError(f"annotation set {name!r} has no version {v} (kept: {sorted(held)})")
        d = f"{held[v]}/{SETS}{name}/v{v}"
        ck = (dataset._root, current, name, v)
        part: dict[str, Any]
        if ck in _CACHE:
            part = _CACHE[ck]
        else:
            meta = _read_set_meta(d, ep)
            cols = {k: _table.tolist(v) for k, v in _table.read(f"{d}/rows.arrow", ep).items()}
            cols.pop("_row", None)
            key = meta["key"]
            # Carried into a version whose rows differ: the set keeps its keys.
            if key in cols:
                stored = cols.pop(key)
            elif held[v] == current:
                # Stored with the rows it annotates, in their order.
                stored = None
            else:
                # Stored in an older manifest version: its keys are that version's.
                stored = _table.tolist(_version_scalars(held[v], ep)[key])
            if stored is None:
                order = np.arange(int(meta["rows"]))
            elif _fingerprint(stored) == _fingerprint(
                keys_cache if keys_cache is not None else (keys_cache := row_keys(dataset, key)[1])
            ):
                order = np.arange(len(stored))
            else:
                assert keys_cache is not None
                pos = {k: i for i, k in enumerate(stored)}
                missing = [k for k in keys_cache if k not in pos]
                if missing:
                    raise ValueError(
                        f"annotation set {name!r} v{v} was built for another version of "
                        f"{dataset._root}: "
                        f"{len(missing)} rows (e.g. {missing[0]!r}) have no annotation; re-annotate"
                    )
                order = np.array([pos[k] for k in keys_cache])
            part = {"meta": meta, "cols": cols, "order": order}
            try:
                part["intervals"] = {
                    k: _table.tolist(v) for k, v in _table.read(f"{d}/intervals.arrow", ep).items()
                }
            except FileNotFoundError:
                pass
            _CACHE[ck] = part
        meta, order = part["meta"], part["order"]
        n_rows = len(order)
        for c, k in meta["columns"].items():
            # columns.arrow stores wire names.
            k = AttrKind(k)
            if c in vals and c not in builtin:
                raise ValueError(f"attribute {c!r} is defined by two annotation sets")
            # An annotation overrides the dataset's own column.
            builtin.discard(c)
            raw = part["cols"][c]
            if k is AttrKind.TAGS:
                arr = np.empty(len(order), object)
                for i, j in enumerate(order):
                    arr[i] = np.asarray(raw[j] or [], np.int32)
            elif k is AttrKind.NUMERIC:
                arr = np.asarray(raw, float)[order]
            else:
                arr = np.asarray(raw, np.int32)[order]
            vals[c], kinds[c] = arr, k
            if c in meta.get("names", {}):
                names[c] = meta["names"][c]
        if "intervals" in part:
            it = dict(part["intervals"])
            if not np.array_equal(order, np.arange(len(order))):
                inv = np.empty(len(order), np.int64)
                inv[order] = np.arange(len(order))
                it["row"] = inv[np.asarray(it["row"])].tolist()
            ivals[name] = {k: np.asarray(v) for k, v in it.items()} | {
                "kinds": {c: AttrKind(k) for c, k in meta.get("interval_columns", {}).items()},
                "names": meta.get("interval_names", {}),
            }
    if not include:
        return dict(vals)
    n = n_rows or (len(next(iter(vals.values()))) if vals else dataset_rows(dataset))
    return Attributes(vals, kinds, names, ivals, n, {c: v for c, v in bs.items() if c in builtin})


def dataset_rows(ds: _Ds) -> int:
    """The dataset's row count.

    Lance: its rows; manifest datasets: meta.arrow, else rows.arrow. Attributes take it from their
    columns; a dataset with none (only blobs and a source column: Sintel pairs) still has rows.

    Args:
        ds: The dataset or pack.
    """
    from forebay import _manifest as M

    try:
        return int(M.read_meta(ds._root.rstrip("/") + "/_forebay", _endpoint(ds))["rows"])
    except FileNotFoundError:
        pass
    return int(_manifest_scalars(ds, text=False).num_rows)
