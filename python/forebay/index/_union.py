"""Union forebay datasets into one (tf.data's `sample_from_datasets` / `choose_from_datasets`).

```python
indexed = forebay.index.union(
    "s3://bucket/mix",
    [forebay.Dataset("s3://bucket/a"), forebay.Dataset("s3://bucket/b")],
    names=["web", "books"],
)
plan = forebay.Plan(
    indexed.dataset,
    weights=forebay.Mixture("dataset", proportion={"web": 0.7, "books": 0.3}),
)
```

The union is a manifest only (nothing copied): rows of every dataset in order, object indices
offset, each dataset's objects named as it is found now; blob columns and scalar columns are the
union (missing values: empty blobs / nulls) plus a `dataset` category column. A number or bool
column keeps the dtype it was written with; where the datasets wrote it in different dtypes, it
takes NumPy's `result_type` of them (int32 and int16: int32), except that int64 and uint64 make
int64 when every value fits, and a type that cannot hold every value exactly (an integer past 2**53
as a float) is refused. A dataset that lacks a number or bool column has nulls there (NaN in a float
column). Declared categories stay categories, and a column that is text in every dataset that has it
stays text. Mixtures, `where=`, rules, resume and `plan_view` then work across datasets like within
one. All datasets live in one store (filesystem / bucket / host)."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from forebay import _table
from forebay._paths import location, path_str
from forebay._table import tolist as _pylist
from forebay._typing import JSON
from forebay import _manifest as M
from forebay._indexed import Indexed
from forebay._output import Reindex
from forebay._indexed import indexed as _indexed

if TYPE_CHECKING:
    from forebay import Dataset


def _common_dtype(column: str, arrays: Sequence[np.ndarray]) -> np.dtype[Any]:
    """The dtype every dataset's values of a number or bool column fit, refusing a loss.

    That is NumPy's `result_type`, except as follows.

    int64 with uint64 is int64 when every value fits it. An integer whose magnitude exceeds 2**53
    never becomes a float.

    Raises:
        ValueError: No dtype holds every value exactly."""
    dt = np.result_type(*arrays)
    ints = [np.ma.compressed(a) for a in arrays if a.dtype.kind in "iu"]
    if dt.kind == "f" and ints and all(a.dtype.kind in "iu" for a in arrays):
        if all(not len(a) or int(a.max()) <= np.iinfo(np.int64).max for a in ints):
            return np.dtype(np.int64)
        raise ValueError(
            f"union: column {column!r} holds int64 and uint64 values past int64; "
            "no dtype holds both"
        )
    if dt.kind == "f" and any(len(a) and max(-int(a.min()), int(a.max())) > 2**53 for a in ints):
        raise ValueError(
            f"union: column {column!r} is a float in one dataset "
            "and an integer past 2**53 in another, "
            "which a float cannot hold exactly; write it with one type"
        )
    return np.dtype(dt)


def _label_names(rows: Mapping[str, Any], declared: Sequence[str] | None) -> list[str] | None:
    """The class names in label order when `label` holds the numbers of `class`, else `None`.

    A number that no name is known for has the name ""."""
    label, names = rows.get("label"), rows.get("class")
    if not isinstance(label, np.ndarray) or label.dtype.kind not in "iu" or names is None:
        return None
    of: dict[int, str] = {}
    for code, name in zip(np.ma.filled(label.astype(np.int64), -1).tolist(), _pylist(names)):
        if code < 0 and name is None:
            continue
        if code < 0 or not isinstance(name, str) or of.setdefault(code, name) != name:
            return None
    if len(set(of.values())) != len(of):
        return None
    if declared is not None and all(c < len(declared) and declared[c] == n for c, n in of.items()):
        return list(declared)
    return [of.get(i, "") for i in range(max(of) + 1)] if of else []


def _is_text(column: Any) -> bool:
    """Whether a column's first value that is there is a string."""
    return isinstance(next((x for x in _pylist(column) if x is not None), None), str)


def _join_labels(
    parts: Sequence[tuple[dict[str, Any], Sequence[str] | None]], names: Sequence[str]
) -> list[str]:
    """Number the labels of `parts` (rows, class names) by one list of names, and return that.

    The list is empty, and the labels stay, when no part's labels have names.

    Raises:
        ValueError: Labels of one part have names, and those of another have none."""
    named = [_label_names(rows, declared) for rows, declared in parts]
    if not any(named):
        return []
    for (rows, _), n, part in zip(parts, named, names):
        label = rows.get("label")
        if n is None and label is not None and any(x is not None for x in _pylist(label)):
            other = next(p for p, m in zip(names, named) if m)
            raise ValueError(
                f"forebay.index.union: the labels of {other!r} have class names and those of "
                f"{part!r} have none, so their classes cannot be matched. Index {part!r} again "
                "with a column 'class' of the names, or without its labels"
            )
    joined = list(dict.fromkeys(c for n in named if n for c in n if c))
    code = {c: i for i, c in enumerate(joined)}
    for (rows, _), n in zip(parts, named):
        if n:
            old = rows["label"]
            # (the last entry is what -1, no class, stays)
            to = np.asarray([*(code.get(c, -1) for c in n), -1], np.int64)
            new = to[np.ma.filled(old.astype(np.int64), -1)]
            mask = np.ma.getmaskarray(old)
            rows["label"] = np.ma.array(new, mask=mask) if mask.any() else new
    return joined


def union(
    manifest_dir: str | os.PathLike[str],
    datasets: Sequence["Dataset"],
    *,
    names: Sequence[str] | None = None,
    endpoint: str | None = None,
    overwrite: bool = False,
) -> Indexed:
    """Join several datasets into one, without copying their data.

    ```python
    indexed = forebay.index.union(
        "data/mix",
        [forebay.Dataset("data/web"), forebay.Dataset("data/books")],
        names=["web", "books"],
    )
    # 70% of the samples come from "web".
    plan = forebay.Plan(
        indexed.dataset,
        global_batch_size=256,
        weights=forebay.Mixture("dataset", proportion={"web": 0.7, "books": 0.3}),
    )
    ```

    The rows are those of every dataset in order, with a `dataset` column that names each row's. A
    column that some datasets lack is empty or missing in their rows.

    Classes are matched by name. Integer labels with class names, as folder names give them, are
    numbered again by the joined list of names: the first dataset's in their order, then those that
    only later ones have, so the labels of the first dataset stay. Where no dataset has class names,
    integer labels keep their values, and the same number in two datasets is one class.

    Args:
        manifest_dir: Where to write the manifest, in the same store as the datasets.
        datasets: The datasets, as [`forebay.Dataset`][forebay.Dataset].
        names: One name per dataset, the values of the `dataset` column. `None` uses the last
            component of each dataset's directory.
        endpoint: The URL of an S3-compatible service. `None` uses AWS.
        overwrite: Replace a dataset that `forebay.ingest`, `forebay.writer` or `forebay.prime`
            wrote at `manifest_dir`, and delete those of its files that the new manifest does not
            name. An indexed dataset gets a new version without it.

    Returns:
        An [`Indexed`][forebay.index.Indexed], whose `dataset` is the union.

    Raises:
        FileExistsError: `manifest_dir` holds a dataset with files of its own, and `overwrite` is
            false.
        TypeError: A dataset is not a `forebay.Dataset`.
        ValueError: There is one dataset, the names are not distinct or not one per dataset, the
            datasets and `manifest_dir` are not in one store, a column is text in one and numbers in
            another, or some datasets have integer labels
            with class names and others without, so their classes cannot be matched.
    """
    manifest_dir = path_str(manifest_dir)
    from forebay import Dataset

    out = location(manifest_dir)
    for d in datasets:
        if not isinstance(d, Dataset):
            raise TypeError(
                f"union(datasets=): forebay.Dataset values, not {type(d).__name__} "
                "(open a directory as forebay.Dataset(dataset_dir))"
            )
    if not datasets:
        raise ValueError("forebay.index.union(datasets=): the list is empty")
    if len(datasets) == 1:
        raise ValueError(
            f"forebay.index.union(datasets=): only {datasets[0].dataset_dir}, which is a dataset "
            "already. A union is of two or more"
        )
    if names and len(names) != len(datasets):
        raise ValueError(
            f"forebay.index.union(names=): {len(names)} names for {len(datasets)} datasets: "
            f"{', '.join(d.dataset_dir for d in datasets)}"
        )
    place = Reindex("forebay.index.union", manifest_dir, overwrite, endpoint)
    uris = [d.dataset_dir for d in datasets]
    names = (
        list(names)
        if names
        else [os.path.basename(u.rstrip("/")) or f"d{i}" for i, u in enumerate(uris)]
    )
    if len(set(names)) != len(names):
        raise ValueError(f"dataset names must differ: {names}")
    M.check_same_store(out, uris)
    parts = [M.read_manifest(u, endpoint) for u in uris]
    joined = _join_labels([(rows, m["classes"].get("class")) for rows, _, m in parts], names)
    blob_cols = sorted({c for _, _, m in parts for c in m["blob_columns"]})
    scalar_cols = [
        c
        for c in dict.fromkeys(c for _, _, m in parts for c in m["scalar_columns"])
        if c != "dataset"
    ]
    blobs: dict[str, tuple[list[int], list[int], list[int]]] = {c: ([], [], []) for c in blob_cols}
    scalars: dict[str, Any] = {c: [] for c in scalar_cols}
    scalars["dataset"] = []
    objects: list[str] = []
    for (rows, objs, meta), u, name in zip(parts, uris, names):
        n = rows.num_rows
        base = len(objects)
        objects += M.objects_at(objs, meta["dataset_uri"], u)
        cols = set(rows)
        for c in blob_cols:
            if f"{c}_object" in cols:
                blobs[c][0].extend(base + int(x) for x in rows[f"{c}_object"])
                blobs[c][1].extend(int(x) for x in rows[f"{c}_offset"])
                blobs[c][2].extend(int(x) for x in rows[f"{c}_len"])
            else:
                for x in blobs[c]:
                    x.extend([0] * n)
        for c in scalar_cols:
            scalars[c].extend(_pylist(rows[c]) if c in cols else [None] * n)
        scalars["dataset"].extend([name] * n)
    # A number or bool column keeps its written dtype; a dataset without it: nulls.
    for c in scalar_cols:
        vs = [rows.get(c) for rows, _, _ in parts]
        arrays = [v for v in vs if isinstance(v, np.ndarray) and v.dtype.kind in "biuf"]
        text = [n for n, v in zip(names, vs) if v is not None and _is_text(v)]
        if arrays and text:
            raise ValueError(
                f"forebay.index.union: column {c!r} holds text in {text[0]!r} and numbers in "
                f"{next(n for n, v in zip(names, vs) if any(v is a for a in arrays))!r}: index one "
                "of them again with the other's type"
            )
        if arrays and len(arrays) == sum(v is not None for v in vs):
            dt = _common_dtype(c, arrays)
            if dt.kind == "f":
                filled = [np.ma.filled(v.astype(dt), np.nan) for v in arrays]
                scalars[c] = np.concatenate(
                    [
                        np.full(rows.num_rows, np.nan, dt) if v is None else filled.pop(0)
                        for v, (rows, _, _) in zip(vs, parts)
                    ]
                )
            else:
                scalars[c] = np.ma.concatenate(
                    [
                        np.ma.masked_all(rows.num_rows, dt)
                        if v is None
                        else np.ma.asarray(v).astype(dt)
                        for v, (rows, _, _) in zip(vs, parts)
                    ]
                )
    # (`dataset` is a category however many rows each dataset has; a column that is text in every
    # dataset that has it stays text)
    cats = ["dataset", *dict.fromkeys(c for _, _, m in parts for c in m["category_columns"])]
    # Class names: the first dataset's order, then the names only later ones have.
    orders: dict[str, dict[str, None]] = {}
    if joined:
        orders["class"] = dict.fromkeys(joined)
    for _, _, m in parts:
        for c, names in m["classes"].items():
            orders.setdefault(c, {}).update(dict.fromkeys(names))
    for c, order in orders.items():
        order.update(dict.fromkeys(sorted({v for v in scalars[c] if v is not None} - set(order))))
    texts = [
        c
        for c in scalar_cols
        if c not in cats
        and all(c in m["text_columns"] for _, _, m in parts if c in m["scalar_columns"])
    ]
    path = M.write_manifest(
        out,
        blobs,
        scalars,
        objects,
        "forebay.index.union",
        None,
        endpoint,
        categories={c: list(orders[c]) if c in orders else None for c in cats},
        texts=texts,
    )
    n = sum(rows.num_rows for rows, _, _ in parts)
    return place.done(_indexed(out, path, n, (*blob_cols, *scalars), None, endpoint))
