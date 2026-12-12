"""Union several forebay datasets into one (tf.data's `sample_from_datasets` / `choose_from_datasets`).

```python
forebay.tools.union.union("s3://bucket/mix", ["s3://bucket/a", "s3://bucket/b"], names=["web", "books"])
plan = forebay.Plan(forebay.Dataset("s3://bucket/mix"), weights=forebay.Mixture("dataset", proportion={"web": .7, "books": .3}))
```

The union is a manifest only (nothing copied): rows of every dataset in order, object indices
offset, each dataset's objects named as it is found now; blob columns and scalar columns are the
union (missing values: empty blobs / nulls) plus a `dataset` category column. A number or bool column keeps the
dtype it was written with; where the datasets wrote it in different dtypes, it takes NumPy's `result_type` of
them (int32 and int16: int32; int64 and uint64: float64), and a number or bool column some dataset lacks is
float64 with NaN for its rows. Declared categories stay categories, and a column that is text in every dataset
that has it stays text. Mixtures, `where=`,
rules, resume and `plan_view` then work across datasets like within one. All datasets live in one
store (filesystem / bucket / host).
"""
from __future__ import annotations

import os
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from forebay import _table
from forebay._paths import location
from forebay._table import tolist as _pylist
from forebay._typing import JSON
from forebay.tools import _manifest as M

if TYPE_CHECKING:
    from forebay import Dataset


def _read_manifest(uri: str, endpoint: str | None = None) -> tuple[_table.Table, list[str], JSON]:
    """(rows table, objects, meta) of a dataset's manifest (local, s3, http)."""
    man = M.manifest_path(uri.rstrip("/") + "/_forebay", endpoint)
    rows = M.read_rows(man, endpoint)
    objects = list(_table.read(man + "/objects.arrow", endpoint)["path"])
    meta: JSON = M.read_meta(man, endpoint)
    return rows, objects, meta


def _objects_at(objects: Iterable[str], built_from: str, now: str) -> list[str]:
    """forebay_manifest::Manifest::objects_at."""
    old, new = M.store_root(built_from), M.store_root(now)
    if old == new:
        return list(objects)
    out: list[str] = []
    for o in objects:
        if o.startswith(old) and (not old or o[len(old):] == "" or o[len(old):].startswith("/")):
            rest = o[len(old):] if old else "/" + o
            out.append((new + rest).lstrip("/"))
        else:
            out.append(o)
    return out


def union(out: str, datasets: Sequence["str | Dataset"], names: Sequence[str] | None = None,
          endpoint: str | None = None) -> str:
    """Write the union manifest of several datasets.

    Args:
        out: Where to write the manifest, in the same store as the datasets.
        datasets: The datasets, as URIs or [`forebay.Dataset`][forebay.Dataset].
        names: One name per dataset, the values of the `dataset` column. `None`: each URI's last path component.
        endpoint: An S3 endpoint override (e.g. MinIO). `None`: the default.

    Returns:
        The manifest's location.

    Raises:
        ValueError: The names are not distinct, or the datasets and `out` are not in one store.
    """
    out = location(out)
    uris = [d if isinstance(d, str) else d.uri for d in datasets]
    names = list(names) if names else [os.path.basename(u.rstrip("/")) or f"d{i}" for i, u in enumerate(uris)]
    if len(set(names)) != len(names):
        raise ValueError(f"dataset names must differ: {names}")
    M.check_same_store(out, uris)
    parts = [_read_manifest(u, endpoint) for u in uris]
    blob_cols = sorted({c for _, _, m in parts for c in m["blob_columns"]})
    scalar_cols = [c for c in dict.fromkeys(c for _, _, m in parts for c in m["scalar_columns"]) if c != "dataset"]
    blobs: dict[str, tuple[list[int], list[int], list[int]]] = {c: ([], [], []) for c in blob_cols}
    scalars: dict[str, Any] = {c: [] for c in scalar_cols}
    scalars["dataset"] = []
    objects: list[str] = []
    for (rows, objs, meta), u, name in zip(parts, uris, names):
        n = rows.num_rows
        base = len(objects)
        objects += _objects_at(objs, meta["dataset_uri"], u)
        cols = set(rows)
        for c in blob_cols:
            if f"{c}.object" in cols:
                blobs[c][0].extend(base + int(x) for x in rows[f"{c}.object"])
                blobs[c][1].extend(int(x) for x in rows[f"{c}.offset"])
                blobs[c][2].extend(int(x) for x in rows[f"{c}.len"])
            else:
                for x in blobs[c]:
                    x.extend([0] * n)
        for c in scalar_cols:
            scalars[c].extend(_pylist(rows[c]) if c in cols else [None] * n)
        scalars["dataset"].extend([name] * n)
    for c in scalar_cols:  # (a number or bool column of every dataset keeps its written dtype)
        vs = [rows.get(c) for rows, _, _ in parts]
        arrays = [v for v in vs if isinstance(v, np.ndarray) and v.dtype.kind in "biuf"]
        if len(arrays) == len(vs):
            scalars[c] = np.concatenate(arrays).astype(np.result_type(*arrays), copy=False)
    # (the parts' declared categories, and `dataset`: a category however many rows each dataset has; a column
    # that is text in every dataset that has it stays text)
    cats = ["dataset", *dict.fromkeys(c for _, _, m in parts for c in m["category_columns"])]
    texts = [c for c in scalar_cols if c not in cats
             and all(c in m["text_columns"] for _, _, m in parts if c in m["scalar_columns"])]
    return M.write_manifest(out, blobs, scalars, objects, "forebay.tools.union", None, endpoint, categories=cats,
                            texts=texts)
