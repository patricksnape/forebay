"""What an indexer published (`forebay.index.files`, `table`, `shards`, `tfrecord`, `lines`, `forebay.lance.index`)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from forebay import Dataset


@dataclass(frozen=True)
class Indexed:
    """What an indexer published: the dataset to sample, and the manifest version it wrote.

    `forebay.Plan(indexed.dataset, ...)` samples the indexed data.

    Attributes:
        dataset: The indexed data as a `forebay.Dataset`. It reads the dataset's current manifest, so a later
            index of the same dataset is what it reads then.
        manifest_path: The manifest version this call published (a `.penstock` file).
        rows: The rows indexed.
        columns: The manifest's columns: the media columns, then the attributes.
    """

    dataset: Dataset
    manifest_path: str
    rows: int
    columns: tuple[str, ...]


def indexed(dataset_uri: str, manifest_path: str, rows: int, columns: tuple[str, ...], out: str | None,
            endpoint: str | None) -> Indexed:
    """The `Indexed` of a manifest published for `dataset_uri` (to `out`, a `_forebay` directory, when given)."""
    from forebay import Dataset

    root = dataset_uri
    if out is not None:
        o = out.rstrip("/\\") if "://" not in out else out.rstrip("/")
        # (a local path may use either separator on Windows; the root keeps the caller's spelling)
        root = o[: -len("_forebay")].rstrip("/\\") if os.path.basename(o) == "_forebay" or o.endswith("/_forebay") else o
    return Indexed(Dataset(root, endpoint=endpoint), manifest_path, int(rows), tuple(columns))
