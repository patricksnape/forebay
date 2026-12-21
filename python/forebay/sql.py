"""Run SQL on forebay's tables, or on your own.

[`Dataset.sql`][forebay.Dataset.sql] and [`PlanView.sql`][forebay.plan_view.PlanView.sql] use this engine, as do the
`where` filters of plans. Call `query` to use other tables:

```python
rows = forebay.sql.query(
    "SELECT label, COUNT(*) AS n FROM t GROUP BY label",
    {"t": {"label": labels}},
)
```

A table is a dict of columns. The engine is DataFusion, whose SQL is close to PostgreSQL's. Use `?` for values and
pass them as arguments. A NaN in a floating-point column counts as NULL, which matches no comparison."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from forebay import _forebay, _table
from forebay.tools import _manifest as M

#: A value a placeholder takes.
SqlValue = str | int | float | bool | None


def literal(v: SqlValue) -> str:
    """The SQL literal of a value: strings quoted (quotes doubled), numbers as written, `None` as NULL.

    Raises:
        TypeError: `v` is not a string, number, bool or None."""
    if v is None:
        return "NULL"
    if isinstance(v, bool):
        return "TRUE" if v else "FALSE"
    if isinstance(v, (int, np.integer)):
        return (
            f"({int(v)})" if v < 0 else str(int(v))
        )  # (parenthesised: `10-?` with -3 is not a `--` comment)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if math.isnan(f):
            return "'NaN'::DOUBLE"
        if math.isinf(f):
            return "'Infinity'::DOUBLE" if f > 0 else "'-Infinity'::DOUBLE"
        return f"({f!r})" if f < 0 else repr(f)
    if isinstance(v, str):
        return "'" + v.replace("'", "''") + "'"
    raise TypeError(
        f"sql: a placeholder takes a str, int, float, bool or None (got {type(v).__name__})"
    )


def bind(query: str, params: Sequence[SqlValue]) -> str:
    """`query` with each `?` outside quotes replaced by the next parameter's literal.

    Raises:
        ValueError: The number of placeholders and parameters differ."""
    out, i, quote = [], 0, None
    for ch in query:
        if quote is not None:
            out.append(ch)
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
            out.append(ch)
        elif ch == "?":
            if i >= len(params):
                raise ValueError(f"sql: more placeholders than the {len(params)} parameters")
            out.append(literal(params[i]))
            i += 1
        else:
            out.append(ch)
    if i != len(params):
        raise ValueError(f"sql: {len(params)} parameters for {i} placeholders")
    return "".join(out)


def query_table(
    query: str,
    tables: Mapping[str, Mapping[str, Any]],
    params: Sequence[SqlValue] = (),
    parquet: Mapping[str, Sequence[str]] | None = None,
    endpoint: str | None = None,
) -> _table.Table:
    """Run `query` and return the result as columns (`forebay._table.Table`).

    Args:
        query: The SQL, with `?` placeholders.
        tables: Table name to its columns.
        params: Values for the placeholders.
        parquet: Table name to Parquet files to query in place: local paths or `s3://` URIs.
        endpoint: The S3 endpoint of `s3://` Parquet files on an S3-compatible store.

    Returns:
        The result's columns."""
    ipc = [(name, _table.encode(cols)) for name, cols in tables.items()]
    raw = _forebay.sql_query(
        bind(query, params), ipc, [(k, list(v)) for k, v in (parquet or {}).items()], endpoint
    )
    return _table.decode(raw)[0]


def query(
    query: str,
    tables: Mapping[str, Mapping[str, Any]],
    params: Sequence[SqlValue] = (),
    parquet: Mapping[str, Sequence[str]] | None = None,
    endpoint: str | None = None,
) -> list[dict[str, Any]]:
    """Run `query` and return one dict per row (see `query_table`)."""
    t = query_table(query, tables, params, parquet, endpoint)
    cols = {k: _table.tolist(v) for k, v in t.items()}
    n = len(next(iter(cols.values()))) if cols else 0
    return [{k: v[i] for k, v in cols.items()} for i in range(n)]


LABELS_FILE = "labels.arrow"
"""A dataset's label table: the manifest version's `labels.arrow` lists its Parquet files (path relative to the
dataset, first_row, rows)."""


def labels(ds: Any) -> dict[str, Any]:
    """Return a dataset's labels as SQL columns.

    `_row` (u64) comes first, then every attribute, with categories as their names and tags as lists of names;
    NaN numbers become NULL.

    Args:
        ds: A `forebay.Dataset` (or `Pack`).

    Returns:
        Column name to values."""
    from forebay.annotations import attributes
    from forebay.options import AttrKind

    a = attributes(ds)
    out: dict[str, Any] = {"_row": np.arange(a.rows, dtype=np.uint64)}
    for c in a.keys():
        v, k, names = a[c], a.kinds.get(c), a.names.get(c)
        if names is not None and k is AttrKind.CATEGORY:
            texts = all(isinstance(n, str) for n in names)
            if texts:
                out[c] = [names[i] if 0 <= i < len(names) else None for i in np.asarray(v).tolist()]
            else:  # (integer names; a code of -1, a null, is NULL)
                codes = np.asarray(v)
                out[c] = np.ma.MaskedArray(
                    np.asarray(
                        [names[i] if 0 <= i < len(names) else 0 for i in codes.tolist()], np.int64
                    ),
                    mask=codes < 0,
                )
        elif names is not None and k is AttrKind.TAGS:
            out[c] = [[str(names[i]) for i in np.asarray(x).tolist()] for x in v]
        else:
            out[c] = list(v) if v.dtype == object else v
    return out


def _label_files(ds: Any) -> list[str] | None:
    """Return the Parquet files of a dataset's label table (local paths or `s3://` URIs), if it has one.

    Primed datasets have one; `None` over HTTP, which DataFusion does not list."""
    root = ds._root.rstrip("/")
    if root.startswith(("http://", "https://")):
        return None
    try:
        man = M.manifest_path(f"{root}/_forebay", getattr(ds, "endpoint", None))
        t = _table.read(f"{man}/{LABELS_FILE}", getattr(ds, "endpoint", None))
    except FileNotFoundError:
        return None
    return [f"{root}/{p}" for p in _table.tolist(t["path"])]


def write_labels(ds: Any) -> list[str]:
    """Write a dataset's label table (`labels`) as Parquet.

    The table goes to `labels/<version>-part-00000.parquet`, named after the current manifest version (or the staged
    version `forebay.tools._manifest.pinned` names, before it is published), and that version's `labels.arrow`
    lists it (`forebay.tools._manifest.amend`).

    Args:
        ds: A `forebay.Dataset`.

    Returns:
        The files written (dataset-relative paths)."""
    import os
    import tempfile

    cols = labels(ds)
    root = ds._root.rstrip("/")
    man = M.manifest_path(
        f"{root}/_forebay", ds.endpoint
    )  # (the version being committed: its label table)
    name = re.split(r"[\\/]", man)[-1].removesuffix(".penstock")
    rel = f"labels/{name if name != '_forebay' else 'v00000000'}-part-00000.parquet"
    with tempfile.TemporaryDirectory(prefix="forebay-labels-") as tmp:
        local = os.path.join(tmp, "part.parquet")
        query_table(f"COPY labels TO {literal(local)} STORED AS PARQUET", {"labels": cols})
        with open(local, "rb") as f:
            _table.put(f"{root}/{rel}", f.read(), ds.endpoint)
    n = len(cols["_row"])
    M.amend(
        man,
        {
            LABELS_FILE: _table.encode(
                {
                    "path": [rel],
                    "first_row": np.asarray([0], np.int64),
                    "rows": np.asarray([n], np.int64),
                }
            )
        },
        ds.endpoint,
    )
    return [rel]


def dataset_query(ds: Any, sql: str, params: Sequence[SqlValue] = ()) -> list[dict[str, Any]]:
    """Run `sql` over a dataset's `labels` table (its Parquet label table when it has one, else `labels(ds)`).

    Args:
        ds: A `forebay.Dataset`.
        sql: The query, with `?` placeholders.
        params: Values for the placeholders.

    Returns:
        One dict per row."""
    files = _label_files(ds)
    if files is not None:
        return query(
            sql, {}, params, parquet={"labels": files}, endpoint=getattr(ds, "endpoint", None)
        )
    return query(sql, {"labels": labels(ds)}, params)


__all__ = [
    "LABELS_FILE",
    "SqlValue",
    "bind",
    "dataset_query",
    "labels",
    "literal",
    "query",
    "query_table",
    "write_labels",
]
