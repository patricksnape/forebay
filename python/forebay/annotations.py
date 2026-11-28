"""Annotations: attributes you sample over, stored beside a dataset and bound to its version.

    ann = fb.annotate(ds, "labels")                         # a new version of annotation set "labels"
    ann.from_paths(r"/(?P<subject>\\d+)/(?P<take>\\w+)\\.mp4")  # columns parsed from the row key (a path)
    ann.from_table("meta.csv", on="path", columns={"split": fb.Category(), "quality": fb.Numeric()})
    ann.from_table("expr.csv", on="path", start="t0", end="t1", columns={"expression": fb.Category()})
    ann.derive("superclass", lambda a: a["label"] // 50)    # computed from attributes already present
    ann.commit()                                            # <dataset>/_forebay/annotations/labels/v1

    attrs = fb.attributes(ds)          # every committed set (latest versions) as numpy arrays per row

Each set is keyed on a stable row key (default: the `source` column, a path; else `id`), and records
the dataset's Lance version and a fingerprint of the keys in row order. Loading checks both: a set
built for another version of the dataset still loads when every key is found (it is re-joined by
key), and fails loudly when keys are missing or ambiguous.

Kinds: Category (values -> int codes, names kept), Numeric (float64), Tags (several categories per
row, e.g. the classes in an image), Intervals (time ranges in seconds with their own attributes;
stored separately, used by units=Intervals(...)). Requires pyarrow and pylance (forebay[annotate]).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Hashable, Iterable, KeysView, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Self, TypeAlias, overload

import numpy as np

from forebay._typing import JSON, I32, NDArray
from forebay.options import AttrKind, Match

if TYPE_CHECKING:
    import lance
    import pandas as pd
    import pyarrow as pa
    import pyarrow.fs as pafs

    from forebay import Dataset, Pack


#: What annotations attach to: a dataset or an image pack (both have a uri, endpoint and region).
_Ds: TypeAlias = "Dataset | Pack"


@dataclass(frozen=True)
class Category:
    """Discrete values (strings or ints); stored as int codes with their names."""


@dataclass(frozen=True)
class Numeric:
    """Numbers (float64); NaN = missing."""


@dataclass(frozen=True)
class Tags:
    """Several categories per row (a list or a separator-joined string)."""
    sep: str = ","


#: A column's declared kind.
ColumnKind: TypeAlias = Category | Numeric | Tags
#: What from_table reads: a path (.csv / .parquet / .arrow), a pyarrow Table, a pandas DataFrame or a dict of lists.
TableLike: TypeAlias = "str | pa.Table | pd.DataFrame | Mapping[str, Sequence[Any]]"


def _kind_of(k: ColumnKind) -> AttrKind:
    """The AttrKind of a column declaration (fb.Category() / Numeric() / Tags())."""
    m = {Category: AttrKind.CATEGORY, Numeric: AttrKind.NUMERIC, Tags: AttrKind.TAGS}.get(type(k))
    if m is None:
        raise TypeError(f"annotation column kind: expected fb.Category(), fb.Numeric() or fb.Tags() (got {k!r})")
    return m


def _ann_root(ds: _Ds) -> str:
    return ds.uri.rstrip("/") + "/_forebay/annotations"


def _fs(ds: _Ds) -> "tuple[pafs.FileSystem, str]":
    """(pyarrow filesystem, path) for the dataset's location (local or s3://)."""
    import pyarrow.fs as pafs

    if ds.uri.startswith("s3://"):
        kw: dict[str, Any] = {}
        if ds.endpoint:
            kw["endpoint_override"] = ds.endpoint
            kw["scheme"] = "http" if ds.endpoint.startswith("http://") else "https"
        if getattr(ds, "region", None):
            kw["region"] = ds.region
        return pafs.S3FileSystem(**kw), ds.uri[len("s3://"):]
    return pafs.LocalFileSystem(), ds.uri


def _lance(ds: _Ds) -> "lance.LanceDataset":
    import lance

    opts: dict[str, str] = {}
    if ds.uri.startswith("s3://"):
        if ds.endpoint:
            opts["aws_endpoint"] = ds.endpoint
            opts["allow_http"] = "true" if ds.endpoint.startswith("http://") else "false"
        for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION", "AWS_DEFAULT_REGION"):
            if os.environ.get(k):
                opts[k.lower()] = os.environ[k]
    return lance.dataset(ds.uri, storage_options=opts or None)


def _manifest_scalars(ds: _Ds, text: bool = True) -> "pa.Table":
    """The scalar columns of a dataset's forebay manifest (datasets that are not Lance, e.g. tar
    shards indexed by forebay.tools.index_shards), as a pyarrow Table in row order; text=False
    leaves out the high-cardinality strings kept in text.arrow (captions, paths)."""
    import pyarrow as pa
    import pyarrow.ipc as ipc

    from forebay.tools import _manifest as M

    path = ds.uri.rstrip("/") + "/_forebay/rows.arrow"
    if ds.uri.startswith(("http://", "https://")):
        import urllib.request

        with urllib.request.urlopen(path) as r:
            tbl = ipc.open_file(pa.BufferReader(r.read())).read_all()
    else:
        fs, root = _fs(ds)
        with fs.open_input_file(root.rstrip("/") + "/_forebay/rows.arrow") as f:
            tbl = ipc.open_file(f).read_all()
    keep = [c for c in tbl.column_names if not c.endswith((".object", ".offset", ".len"))]
    tbl = tbl.select(keep)
    if text:
        t = M.read_text_table(ds.uri.rstrip("/") + "/_forebay", getattr(ds, "endpoint", None))
        if t is not None:
            for c in t.column_names:
                tbl = tbl.append_column(c, t.column(c))
    return tbl


def _manifest_version(ds: _Ds) -> int:
    import json

    fs, root = _fs(ds)
    try:
        with fs.open_input_file(root.rstrip("/") + "/_forebay/meta.json") as f:
            return int(json.loads(f.read()).get("dataset_version", 0))
    except (OSError, ValueError):
        return 0


def _is_lance(ds: _Ds) -> bool:
    if ds.uri.startswith(("http://", "https://")):
        return False
    try:
        _lance(ds)
        return True
    except Exception:  # noqa: BLE001 (not a Lance dataset)
        return False


def row_keys(ds: _Ds, key: str | None = None) -> tuple[str, list[str | int]]:
    """(key column, keys in row order): `key`, else `source`, else `id` (Lance datasets, or the
    manifest's scalar columns otherwise)."""
    if _is_lance(ds):
        d = _lance(ds)
        names = d.schema.names

        def get(c: str) -> list[str | int]:
            keys: list[str | int] = d.to_table(columns=[c]).column(c).to_pylist()
            return keys

    else:
        t = _manifest_scalars(ds)
        names = t.column_names

        def get(c: str) -> list[str | int]:
            keys: list[str | int] = t.column(c).to_pylist()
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


def _codes(values: Sequence[Hashable | None]) -> tuple[I32, list[Hashable]]:
    """(int32 codes, names) of categorical values; None/NaN -> -1."""
    names: dict[Hashable, int] = {}
    out = np.empty(len(values), np.int32)
    for i, v in enumerate(values):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            out[i] = -1
            continue
        out[i] = names.setdefault(v, len(names))
    return out, [n for n, _ in sorted(names.items(), key=lambda kv: kv[1])]


@dataclass
class Annotator:
    """Builds one new version of an annotation set (see module docs). Columns are aligned to the
    dataset's rows as they are added; nothing is written until commit()."""

    ds: _Ds
    name: str
    key: str | None = None
    columns: dict[str, tuple[AttrKind, list[Any]]] = field(default_factory=dict)  # name -> (AttrKind, per-row values list)
    intervals: list[tuple[int, float, float, dict[str, Any]]] = field(default_factory=list)  # (row, start, end, {attr: value})
    interval_kinds: dict[str, AttrKind] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.ds.uri.startswith(("http://", "https://")):
            raise ValueError(f"{self.ds.uri}: read-only (http): annotate a local or s3:// copy of the manifest")
        self.key, self.keys = row_keys(self.ds, self.key)
        self.index = {k: i for i, k in enumerate(self.keys)}
        if len(self.index) != len(self.keys):
            raise ValueError(f"row key column {self.key!r} has duplicate values: pass a unique key=")
        # Lance datasets: their version; other manifests (index_files / shards / records / unions):
        # the manifest's. Sets are matched by row-key fingerprint either way.
        self.version = _lance(self.ds).version if _is_lance(self.ds) else _manifest_version(self.ds)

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
        """Named groups of `pattern` (a regex searched in each row key) become columns, Category by
        default. Rows that do not match get None."""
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

    def from_table(self, table: TableLike, on: str, columns: Mapping[str, ColumnKind] | None = None,
                   start: str | None = None, end: str | None = None, match: Match = Match.EXACT) -> Self:
        """Columns of `table` (a path to .csv / .parquet / .arrow, a pyarrow Table, or a dict of
        lists) joined to rows by `on` (values of the row key; match=fb.Match.BASENAME compares file
        names). With `start` and `end` (seconds), rows are intervals: several per dataset row, each
        with its own attributes. `columns`: name -> kind (default: every other column, Category for
        strings, Numeric for numbers)."""
        t = _read_table(table)
        if on not in t:
            raise ValueError(f"table has no column {on!r}")
        rows, miss = self._rows_of(t[on], Match.of(match, "from_table(match=)"))
        if miss:
            print(f"forebay.annotate: {miss} of {len(rows)} table rows match no dataset row (ignored)")
        skip = {on, start, end}
        cols: Mapping[str, ColumnKind] = columns or {c: (Numeric() if _numeric(t[c]) else Category()) for c in t if c not in skip}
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
                        x = [s.strip() for s in x.split(kind.sep) if s.strip()]
                    v[r] = float(x) if isinstance(kind, Numeric) and x is not None else x
            self._set(c, kind, v)
        return self

    def from_coco(self, path: str, prefix: str = "") -> Self:
        """COCO instances JSON: per image, `objects` (Tags: the category names present) and
        `n_objects` (Numeric). Images are matched to rows by file name (`prefix` + file_name, else
        basename)."""
        with open(path) as f:
            coco = json.load(f)
        cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
        per: dict[int, list[str]] = {}
        for a in coco.get("annotations", []):
            per.setdefault(a["image_id"], []).append(cats.get(a["category_id"], str(a["category_id"])))
        files: list[str] = []
        objs: list[list[str]] = []
        counts: list[float] = []
        for im in coco.get("images", []):
            files.append(prefix + im["file_name"])
            o = per.get(im["id"], [])
            objs.append(sorted(set(o)))
            counts.append(float(len(o)))
        return self.from_table({"file": files, "objects": objs, "n_objects": counts}, on="file",
                               columns={"objects": Tags(), "n_objects": Numeric()}, match=Match.BASENAME)

    def from_label_studio(self, path: str, data_key: str | None = None) -> Self:
        """A Label Studio JSON export. Per task: `choices` results become a Category per control
        (Tags when several are chosen), `rectanglelabels` / `polygonlabels` become Tags of the labels
        drawn, and timeline `labels` with start / end (audio, video; seconds) become intervals.
        Tasks are matched to rows by the media file name in task['data'][data_key] (default: the
        first value)."""
        with open(path) as f:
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
            for r in (anns[0].get("result", []) if anns else []):
                v, ctl = r.get("value", {}), r.get("from_name", "label")
                if r.get("type") == "choices":
                    row.setdefault(ctl, []).extend(v.get("choices", []))
                elif r.get("type") in ("rectanglelabels", "polygonlabels", "keypointlabels", "brushlabels"):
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
            table[ctl] = [sorted(set(m[i])) if multi else (m[i][0] if m.get(i) else None) if i in m else None
                          for i in range(len(files))]
            kinds[ctl] = Tags() if multi else Category()
        if kinds:
            self.from_table(table, on="file", columns=kinds, match=Match.BASENAME)
        if ints["file"]:
            self.from_table(ints, on="file", start="start", end="end", columns={"label": Category()},
                            match=Match.BASENAME)
        return self

    def from_cvat_video(self, path: str, file: str, fps: float) -> Self:
        """A "CVAT for video 1.1" XML for one video (`file`, matched by basename): each track becomes
        intervals of its label while visible (outside=0), and frame <tag>s become intervals over
        runs of consecutive frames; frames are converted to seconds with `fps`."""
        import xml.etree.ElementTree as ET

        root = ET.parse(path).getroot()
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
            self.from_table(ints, on="file", start="start", end="end", columns={"label": Category()},
                            match=Match.BASENAME)
        return self

    def derive(self, name: str, fn: Callable[[dict[str, NDArray]], NDArray | Sequence[Any]],
               kind: ColumnKind | None = None) -> Self:
        """A column computed from the attributes known so far (this set's columns plus the
        dataset's committed sets): fn(attrs: dict of numpy arrays) -> per-row values."""
        attrs = attributes(self.ds, include=False)
        for c, (k, col) in self.columns.items():
            attrs[c] = _as_array(k, col)[0]
        v = np.asarray(fn(attrs))
        if len(v) != len(self.keys):
            raise ValueError(f"derive({name!r}): {len(v)} values for {len(self.keys)} rows")
        kind = kind or (Numeric() if v.dtype.kind == "f" else Category())
        self._set(name, kind, v.tolist())
        return self

    def commit(self) -> str:
        """Write the set as the next version under <dataset>/_forebay/annotations/<name>/."""
        import pyarrow as pa
        import pyarrow.feather as feather

        fs, root = _fs(self.ds)
        base = f"{root.rstrip('/')}/_forebay/annotations/{self.name}"
        version = _next_version(fs, base)
        d = f"{base}/v{version}"
        fs.create_dir(d, recursive=True)
        arrays: dict[str, NDArray] = {}
        kinds: dict[str, AttrKind] = {}
        names: dict[str, list[Any]] = {}
        assert self.key is not None  # (set in __post_init__)
        for c, (k, v) in self.columns.items():
            a, nm = _as_array(k, v)
            arrays[c] = a
            kinds[c] = k
            if nm is not None:
                names[c] = nm
        tbl: dict[str, Any] = {self.key: self.keys}
        for c, a in arrays.items():
            if kinds[c] is AttrKind.TAGS:
                tbl[c] = [list(x) for x in a]
            else:
                tbl[c] = a
        with fs.open_output_stream(f"{d}/rows.arrow") as f:
            feather.write_feather(pa.table(tbl), f, compression="zstd")
        if self.intervals:
            it: dict[str, Any] = {"row": [r for r, _, _, _ in self.intervals], "start": [a for _, a, _, _ in self.intervals],
                  "end": [b for _, _, b, _ in self.intervals]}
            inames: dict[str, list[Any]] = {}
            for c, k in self.interval_kinds.items():
                vals = [x[c] for _, _, _, x in self.intervals]
                if k is AttrKind.NUMERIC:
                    it[c] = np.asarray(vals, float)
                else:
                    codes, nm = _codes(vals)
                    it[c] = codes
                    inames[c] = nm
            with fs.open_output_stream(f"{d}/intervals.arrow") as f:
                feather.write_feather(pa.table(it), f, compression="zstd")
        else:
            inames = {}
        meta: JSON = {
            "format": 1, "name": self.name, "version": version, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "dataset": self.ds.uri, "dataset_version": self.version, "key": self.key, "rows": len(self.keys),
            "fingerprint": _fingerprint(self.keys), "columns": {c: k.value for c, k in kinds.items()},
            "names": names, "interval_columns": {c: k.value for c, k in self.interval_kinds.items()}, "interval_names": inames, "intervals": len(self.intervals),
        }
        with fs.open_output_stream(f"{d}/meta.json") as f:
            f.write(json.dumps(meta, indent=1, default=str).encode())
        return f"{self.ds.uri.rstrip('/')}/_forebay/annotations/{self.name}/v{version}"


def _numeric(col: Sequence[Any]) -> bool:
    return all(isinstance(x, (int, float)) or x is None for x in col[:1000]) and \
        any(isinstance(x, (int, float)) for x in col[:1000])


def _as_array(kind: AttrKind, values: Sequence[Any]) -> tuple[NDArray, list[Any] | None]:
    """(numpy array, category names or None) of one column."""
    if kind is AttrKind.NUMERIC:
        return np.asarray(values, float), None
    if kind is AttrKind.TAGS:
        flat = sorted({t for v in values if v for t in (v if isinstance(v, (list, tuple)) else [v])}, key=str)
        idx = {t: i for i, t in enumerate(flat)}
        arr = np.empty(len(values), object)
        for i, v in enumerate(values):
            arr[i] = np.asarray([idx[t] for t in (v if isinstance(v, (list, tuple)) else [v])] if v else [], np.int32)
        return arr, [str(t) for t in flat]
    codes, names = _codes(values)
    return codes, [n if isinstance(n, (int, float, str)) else str(n) for n in names]


def _read_table(t: TableLike) -> dict[str, list[Any]]:
    """A dict of column lists from a path (csv, parquet, arrow/feather), a pyarrow Table, a pandas
    DataFrame or a dict."""
    if isinstance(t, dict):
        return {k: list(v) for k, v in t.items()}
    if isinstance(t, str):
        import pyarrow as pa

        if t.endswith(".csv"):
            import pyarrow.csv as pcsv

            tb = pcsv.read_csv(t)
        elif t.endswith(".parquet"):
            import pyarrow.parquet as pq

            tb = pq.read_table(t)
        else:
            import pyarrow.feather as feather

            tb = feather.read_table(t)
        t = tb
    if hasattr(t, "to_pydict"):
        pydict: dict[str, list[Any]] = t.to_pydict()
        return pydict
    if hasattr(t, "to_dict"):
        return {k: list(v) for k, v in t.to_dict(orient="list").items()}
    raise TypeError("table: a path, a pyarrow Table, a pandas DataFrame or a dict of lists")


def _next_version(fs: "pafs.FileSystem", base: str) -> int:
    import pyarrow.fs as pafs

    try:
        infos = fs.get_file_info(pafs.FileSelector(base, allow_not_found=True))
    except Exception:
        return 1
    vs = [int(i.base_name[1:]) for i in infos if i.base_name.startswith("v") and i.base_name[1:].isdigit()]
    return max(vs, default=0) + 1


def annotate(ds: _Ds, name: str, key: str | None = None) -> Annotator:
    """Start a new version of annotation set `name` for dataset `ds` (see module docs)."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError("annotation set names use letters, digits, _ . -")
    return Annotator(ds, name, key)


def list_annotations(ds: _Ds) -> dict[str, list[int]]:
    """{set name: [versions]} committed for `ds`."""
    import pyarrow.fs as pafs

    if ds.uri.startswith(("http://", "https://")):
        return {}  # read-only HTTP datasets: no annotation listing
    fs, root = _fs(ds)
    base = f"{root.rstrip('/')}/_forebay/annotations"
    out: dict[str, list[int]] = {}
    for i in fs.get_file_info(pafs.FileSelector(base, allow_not_found=True)):
        if i.type == pafs.FileType.Directory:
            vs = sorted(int(j.base_name[1:]) for j in fs.get_file_info(pafs.FileSelector(i.path))
                        if j.base_name.startswith("v") and j.base_name[1:].isdigit())
            if vs:
                out[i.base_name] = vs
    return out


@dataclass
class Attributes:
    """Per-row attributes of a dataset (numpy arrays, row order), their kinds and category names,
    plus interval tables. Mapping access: attrs["subject"]."""

    values: dict[str, NDArray]
    kinds: dict[str, AttrKind]
    names: dict[str, list[Any]]
    intervals: dict[str, dict[str, Any]]  # set name -> {"row", "start", "end", columns..., "kinds": {column: AttrKind}, "names"}
    rows: int

    def __post_init__(self) -> None:
        for c, k in self.kinds.items():
            AttrKind.of(k, f"Attributes.kinds[{c!r}]")

    def __getitem__(self, k: str) -> NDArray:
        return self.values[k]

    def __contains__(self, k: object) -> bool:
        return k in self.values

    def keys(self) -> KeysView[str]:
        return self.values.keys()

    def label(self, attr: str, code: int) -> Any:  # (the category's name: a string, or the integer value for integer columns)
        """The name of category code `code` of `attr`."""
        return self.names[attr][code]


_CACHE: dict[tuple[object, ...], Any] = {}  # (uri, "__builtin__") -> builtin attributes; (uri, set, version) -> a loaded set


def builtin_attributes(ds: _Ds) -> tuple[dict[str, NDArray], dict[str, AttrKind], dict[str, list[Any]]]:
    """The dataset's own scalar columns as attributes (values, kinds, names): integer `label` /
    `class` columns and string columns with repeats are categories; other numbers numeric. Blob
    columns and unique keys are skipped."""
    import pyarrow as pa

    ck = (ds.uri, "__builtin__")
    if ck in _CACHE:
        cached: tuple[dict[str, NDArray], dict[str, AttrKind], dict[str, list[Any]]] = _CACHE[ck]
        return cached
    vals: dict[str, NDArray] = {}
    kinds: dict[str, AttrKind] = {}
    names: dict[str, list[Any]] = {}
    load: Callable[[], pa.Table]
    if _is_lance(ds):
        d = _lance(ds)
        scalar = [f.name for f in d.schema if not (f.metadata and b"lance-encoding:blob" in f.metadata)
                  and not pa.types.is_binary(f.type) and not pa.types.is_large_binary(f.type)]

        def load() -> pa.Table:
            t: pa.Table = d.to_table(columns=scalar)
            return t

    else:
        mt = _manifest_scalars(ds, text=False)  # (text columns are never attributes)
        scalar = [c for c in mt.column_names if c != "source"]

        def load() -> pa.Table:
            return mt.select(scalar)

    if scalar:
        t = load()
        for c in scalar:
            col = t.column(c)
            typ = col.type
            if pa.types.is_integer(typ) or pa.types.is_floating(typ):
                a = col.to_numpy(zero_copy_only=False)
                idlike = c in ("label", "class", "category", "speaker", "subject", "video", "episode", "task",
                               "chapter", "source", "split", "fold") or c.endswith("_id")
                if idlike and pa.types.is_integer(typ) and c != "id":
                    uniq, inv = np.unique(a, return_inverse=True)
                    vals[c], kinds[c] = inv.astype(np.int32), AttrKind.CATEGORY
                    names[c] = [int(x) for x in uniq]
                elif c != "id":
                    vals[c], kinds[c] = a.astype(float), AttrKind.NUMERIC
            elif pa.types.is_string(typ) or pa.types.is_large_string(typ):
                v = col.to_pylist()
                if len(set(v)) < 0.5 * len(v):
                    codes, nm = _codes(v)
                    vals[c], kinds[c], names[c] = codes, AttrKind.CATEGORY, nm
    _CACHE[ck] = (vals, kinds, names)
    return vals, kinds, names


@overload
def attributes(ds: _Ds, sets: Mapping[str, int] | None = None, include: Literal[True] = True) -> Attributes: ...


@overload
def attributes(ds: _Ds, sets: Mapping[str, int] | None, include: Literal[False]) -> dict[str, NDArray]: ...


@overload
def attributes(ds: _Ds, sets: Mapping[str, int] | None = None, *, include: Literal[False]) -> dict[str, NDArray]: ...


def attributes(ds: _Ds, sets: Mapping[str, int] | None = None, include: bool = True) -> Attributes | dict[str, NDArray]:
    """Every committed annotation set of `ds` (latest version unless `sets` = {name: version}), as
    an Attributes of numpy arrays aligned to the dataset's rows. include=False returns a plain dict
    (used while building). Checks each set against the dataset (version, row-key fingerprint);
    re-joins by key if the dataset changed, and raises if keys are missing."""
    import pyarrow.feather as feather

    avail = list_annotations(ds)
    fs, root = _fs(ds)
    bv, bk, bn = builtin_attributes(ds)
    vals, kinds, names = dict(bv), dict(bk), dict(bn)
    ivals: dict[str, dict[str, Any]] = {}
    builtin = set(bv)
    keys_cache: list[str | int] | None = None
    n_rows: int | None = None
    for name, versions in sorted(avail.items()):
        v = (sets or {}).get(name, versions[-1])
        d = f"{root.rstrip('/')}/_forebay/annotations/{name}/v{v}"
        ck = (ds.uri, name, v)
        part: dict[str, Any]
        if ck in _CACHE:
            part = _CACHE[ck]
        else:
            with fs.open_input_stream(f"{d}/meta.json") as f:
                meta = json.loads(f.read())
            with fs.open_input_file(f"{d}/rows.arrow") as f:
                tbl = feather.read_table(f)
            cols = tbl.to_pydict()
            key = meta["key"]
            stored = cols.pop(key)
            if keys_cache is None:
                keys_cache = row_keys(ds, key)[1]
            if _fingerprint(keys_cache) == meta["fingerprint"]:
                order = np.arange(len(stored))
            else:
                pos = {k: i for i, k in enumerate(stored)}
                missing = [k for k in keys_cache if k not in pos]
                if missing:
                    raise ValueError(f"annotation set {name!r} v{v} was built for another version of {ds.uri}: "
                                     f"{len(missing)} rows (e.g. {missing[0]!r}) have no annotation; re-annotate")
                order = np.array([pos[k] for k in keys_cache])
            part = {"meta": meta, "cols": cols, "order": order}
            if os.path.exists(f"{d}/intervals.arrow") or not ds.uri.startswith("/"):
                try:
                    with fs.open_input_file(f"{d}/intervals.arrow") as f:
                        part["intervals"] = feather.read_table(f).to_pydict()
                except (FileNotFoundError, OSError):
                    pass
            _CACHE[ck] = part
        meta, order = part["meta"], part["order"]
        n_rows = len(order)
        for c, k in meta["columns"].items():
            k = AttrKind(k)   # (meta.json: wire names)
            if c in vals and c not in builtin:
                raise ValueError(f"attribute {c!r} is defined by two annotation sets")
            builtin.discard(c)  # an annotation overrides the dataset's own column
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
                "kinds": {c: AttrKind(k) for c, k in meta.get("interval_columns", {}).items()}, "names": meta.get("interval_names", {})}
    if not include:
        return dict(vals)
    n = n_rows or (len(next(iter(vals.values()))) if vals else dataset_rows(ds))
    return Attributes(vals, kinds, names, ivals, n)


def dataset_rows(ds: _Ds) -> int:
    """The dataset's row count (Lance: its rows; manifest datasets: meta.json, else rows.arrow).
    Attributes take it from their columns; a dataset with none (only blobs and a source column:
    Sintel pairs) still has rows."""
    if _is_lance(ds):
        return int(_lance(ds).count_rows())
    fs, root = _fs(ds)
    try:
        with fs.open_input_stream(f"{root.rstrip('/')}/_forebay/meta.json") as f:
            return int(json.loads(f.read())["rows"])
    except (OSError, KeyError, ValueError):
        return int(_manifest_scalars(ds, text=False).num_rows)
