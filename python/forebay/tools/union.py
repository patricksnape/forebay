"""Union several forebay datasets into one (tf.data's `sample_from_datasets` / `choose_from_datasets`).

```python
forebay.tools.union.union("s3://bucket/mix", ["s3://bucket/a", "s3://bucket/b"], names=["web", "books"])
plan = fb.Plan(fb.Dataset("s3://bucket/mix"), weights=fb.Mixture("dataset", proportion={"web": .7, "books": .3}))
```

The union is a manifest only (nothing copied): rows of every dataset in order, object indices
offset, each dataset's objects named as it is found now; blob columns and scalar columns are the
union (missing values: empty blobs / nulls) plus a `dataset` category column. Mixtures, `where=`,
rules, resume and `plan_view` then work across datasets like within one. All datasets live in one
store (filesystem / bucket / host).
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

from forebay._typing import JSON
from forebay.tools import _manifest as M
from forebay._paths import location

if TYPE_CHECKING:
    import pyarrow as pa

    from forebay import Dataset


def _read_manifest(uri: str, endpoint: str | None = None) -> tuple[pa.Table, list[str], JSON]:
    """(rows table, objects, meta) of a dataset's manifest (local, s3, gs, http)."""
    import pyarrow as pa
    import pyarrow.ipc as ipc

    def get(name: str) -> bytes:
        with M.open_ranged(uri.rstrip("/") + "/_forebay/" + name, endpoint) as f:
            data: bytes = f.read()
            return data

    rows = M.read_rows(uri.rstrip("/") + "/_forebay", endpoint)
    objects = ipc.open_file(pa.BufferReader(get("objects.arrow"))).read_all().column("path").to_pylist()
    meta: JSON = json.loads(get("meta.json"))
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
        datasets: The datasets, as URIs or [`fb.Dataset`][forebay.Dataset].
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
    scalars: dict[str, list[Any]] = {c: [] for c in scalar_cols}
    scalars["dataset"] = []
    objects: list[str] = []
    for (rows, objs, meta), u, name in zip(parts, uris, names):
        n = rows.num_rows
        base = len(objects)
        objects += _objects_at(objs, meta["dataset_uri"], u)
        cols = set(rows.column_names)
        for c in blob_cols:
            if f"{c}.object" in cols:
                blobs[c][0].extend(base + int(x) for x in rows.column(f"{c}.object").to_pylist())
                blobs[c][1].extend(rows.column(f"{c}.offset").to_pylist())
                blobs[c][2].extend(rows.column(f"{c}.len").to_pylist())
            else:
                for x in blobs[c]:
                    x.extend([0] * n)
        for c in scalar_cols:
            scalars[c].extend(rows.column(c).to_pylist() if c in cols else [None] * n)
        scalars["dataset"].extend([name] * n)
    return M.write_manifest(out, blobs, scalars, objects, "forebay.tools.union", None, endpoint)
