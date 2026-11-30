"""Convert manifests written by an older forebay (format 1, metadata in JSON files) to format 2 (Arrow).

    python -m forebay.tools.upgrade_manifest DATASET [DATASET ...] [--endpoint URL] [--keep-json]

For each dataset, `_forebay/meta.json` becomes `meta.arrow` + `columns.arrow`, `_forebay/kinds.json` becomes
`kinds.arrow`, every annotation set version's `meta.json` becomes `meta.arrow` + `columns.arrow`, and
`volumes.json` becomes `volumes.arrow`. The JSON files are removed afterwards (`--keep-json` leaves them).
The rows, objects and text tables are unchanged. This is the only place forebay reads its old JSON metadata.
"""
from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from typing import Any

import numpy as np

from forebay import _table
from forebay.tools import _manifest as M


def _get_json(uri: str, endpoint: str | None) -> dict[str, Any] | None:
    try:
        d: dict[str, Any] = json.loads(_table.get(uri, endpoint))
        return d
    except FileNotFoundError:
        return None


def upgrade(dataset: str, endpoint: str | None = None, keep_json: bool = False) -> list[str]:
    """Convert one dataset's manifest; return the JSON files it converted."""
    from forebay.annotations import _write_set_meta

    man = dataset.rstrip("/") + "/_forebay"
    done: list[str] = []
    meta = _get_json(f"{man}/meta.json", endpoint)
    if meta is not None:
        mb, cb = M.encode_meta(meta)
        _table.put(f"{man}/{M.COLUMNS_FILE}", cb, endpoint)
        _table.put(f"{man}/{M.META_FILE}", mb, endpoint)
        done.append(f"{man}/meta.json")
    kinds = _get_json(f"{man}/kinds.json", endpoint)
    if kinds is not None:
        _table.put(f"{man}/{M.KINDS_FILE}", _table.encode(M.encode_kinds(kinds)), endpoint)
        done.append(f"{man}/kinds.json")
    vol = _get_json(f"{man}/volumes.json", endpoint)
    if vol is not None:
        _table.write(f"{man}/volumes.arrow", {k: np.asarray([int(v)], np.int64) for k, v in vol.items()}, endpoint)
        done.append(f"{man}/volumes.json")
    try:
        listing = _table.listing(f"{man}/annotations", endpoint)
    except (FileNotFoundError, OSError):
        listing = []
    for p, _ in listing:
        parts = p.split("/")
        if len(parts) == 3 and parts[2] == "meta.json":
            d = f"{man}/annotations/{parts[0]}/{parts[1]}"
            m = _get_json(f"{d}/meta.json", endpoint)
            if m is not None:
                m.setdefault("intervals", 0)
                m.setdefault("interval_columns", {})
                m.setdefault("interval_names", {})
                _write_set_meta(d, m, endpoint)
                done.append(f"{d}/meta.json")
    if not keep_json:
        for p in done:
            _table.delete(p, endpoint)
    return done


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--endpoint", default=None)
    ap.add_argument("--keep-json", action="store_true")
    a = ap.parse_args(argv)
    for ds in a.datasets:
        done = upgrade(ds if "://" in ds else os.path.abspath(ds), a.endpoint, a.keep_json)
        print(f"{ds}: converted {len(done)} file(s)" + ("" if done else " (already format 2, or no manifest)"))


if __name__ == "__main__":
    main()
