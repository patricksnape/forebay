"""A plan's working set: the expected uses of every row, compiled once and cached per plan and dataset version.

Compiling `where`, `rows` and weight terms needs every attribute in memory; the result is one float64 per row
(8 B), so a later run of the same plan over the same dataset maps the cached table instead. The key is the plan's
fields that decide it (`where`, `rows`, `weights`, `epoch_size`) and the dataset's identity: its URI, its manifest
(metadata, and the size and modification time of its row tables) and the versions of its annotation sets. Any
change to those builds a new working set.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any

import numpy as np

from forebay import _table
from forebay._typing import F64, NDArray

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "forebay", "working")
"""Where working sets are cached (one file per plan and dataset version)."""


def selected_rows(rows: Any) -> NDArray:
    """`Plan(rows=)` as the sorted, distinct row numbers it selects (a selection is membership).

    Raises:
        ValueError: A table has no `_row` column."""
    if isinstance(rows, dict) or hasattr(rows, "column_names"):
        names = list(rows) if isinstance(rows, dict) else list(rows.column_names)
        if "_row" not in names:
            raise ValueError(f"Plan(rows=): a table needs a _row column (has {names})")
        col = rows["_row"] if isinstance(rows, dict) else rows.column("_row")
        rows = col.to_numpy() if hasattr(col, "to_numpy") else col
    return np.unique(np.asarray(rows, np.int64).ravel())


def selection(rows: Any, n: int) -> np.ndarray:
    """`Plan(rows=)` as a bool mask over `n` dataset rows.

    `rows` is row numbers (a sequence or array) or a table with a `_row` column (a mapping of columns, or an Arrow
    table). For `Dataset.sql` results, extract the `_row` value from each returned dict.

    Raises:
        ValueError: A row is outside the dataset, or the table has no `_row` column."""
    r = selected_rows(rows)
    if len(r) and (r.min() < 0 or r.max() >= n):
        raise ValueError(
            f"Plan(rows=): rows must be in [0, {n}) (got {int(r.min())}..{int(r.max())})"
        )
    m = np.zeros(n, bool)
    m[r] = True
    return m


def _dataset_stamp(ds: Any) -> str | None:
    """The dataset's identity for the cache key; `None` when it has no manifest to stamp (no caching)."""
    from forebay.annotations import list_annotations
    from forebay.tools import _manifest as M

    root = ds._root.rstrip("/") + "/_forebay"
    ep = getattr(ds, "endpoint", None)
    try:
        meta = M.read_meta(root, ep)
    except (FileNotFoundError, ValueError, OSError):
        return None
    files: list[tuple[str, int, int | str]] = []
    current = M.manifest_path(root, ep)  # (the version's penstock: a new commit is a new name)
    if "://" not in ds._root or ds._root.startswith("file://"):
        for d, names in ((root, (os.path.basename(current),)),):
            for f in names:
                try:
                    st = os.stat(os.path.join(d.removeprefix("file://"), f))
                except FileNotFoundError:
                    continue
                files.append((f, st.st_size, st.st_mtime_ns))
    else:
        try:
            files = [
                (p, int(s), tag)
                for p, s, tag in _table.listing_stat(root, ep)
                if p == os.path.basename(current)
            ]
        except (FileNotFoundError, OSError):
            return None
    anns = sorted((k, tuple(v)) for k, v in list_annotations(ds).items())
    return repr((ds._root, current, sorted((k, repr(v)) for k, v in meta.items()), files, anns))


def key(plan: Any, units: Any = None) -> str | None:
    """The cache key of `plan`'s working set; `None` when it is not cached.

    It is not cached for a pipeline's compiled units of videos (`units`), or without a manifest."""
    if units is not None:
        return None
    stamp = _dataset_stamp(plan.dataset)
    if stamp is None:
        return None
    h = hashlib.sha256(stamp.encode())
    h.update(repr((plan.where, plan.epoch_size)).encode())
    w = plan.weights
    if w is None or hasattr(w, "factors"):
        h.update(repr(w).encode())  # (terms are dataclasses: their repr is their value)
    else:
        h.update(np.ascontiguousarray(np.asarray(w, np.float64)).tobytes())
    if plan.rows is not None:
        r = plan.rows
        if isinstance(r, dict) or hasattr(r, "column_names"):
            col = r["_row"] if isinstance(r, dict) else r.column("_row")
            r = col.to_numpy() if hasattr(col, "to_numpy") else col
        h.update(b"rows")
        h.update(np.ascontiguousarray(np.asarray(r, np.int64)).tobytes())
    return h.hexdigest()


def load(k: str, cache_dir: str | None = None) -> F64 | None:
    """The cached working set for key `k`, if there is one."""
    path = os.path.join(cache_dir or CACHE_DIR, f"{k}.arrow")
    try:
        return np.asarray(_table.read(path)["uses"], np.float64)
    except (FileNotFoundError, OSError, KeyError, ValueError):
        return None


def save(k: str, uses: F64, cache_dir: str | None = None) -> None:
    """Cache a working set (written to a temporary name, then renamed: readers never see a partial file)."""
    d = cache_dir or CACHE_DIR
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{k}.arrow")
    tmp = f"{path}.{os.getpid()}.tmp"
    _table.write(tmp, {"uses": np.asarray(uses, np.float64)})
    os.replace(tmp, path)
