"""What an indexer or the writer published.

The indexers are `forebay.index.files`, `table`, `shards`, `tfrecord`, `lines` and
`forebay.index.lance`."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from forebay import Dataset


@dataclass(frozen=True)
class Indexed:
    """What `forebay.index` or `forebay.writer` published: the dataset, and its manifest version.

    `forebay.Plan(indexed.dataset, ...)` samples the data.

    Attributes:
        dataset: The data as a `forebay.Dataset`. It reads the dataset's current manifest,
            so a later index of the same dataset is what it reads then.
        manifest_path: The manifest version this call published (a `.penstock` file), an absolute
            path or a URL.
        rows: The number of rows.
        columns: The manifest's columns: the media columns, then the attributes.
        replaced: The manifest version that this one took the place of, or `None` when the directory
            held no dataset. It is deleted if the dataset it was of was overwritten.
    """

    dataset: Dataset
    manifest_path: str
    rows: int
    columns: tuple[str, ...]
    replaced: str | None = None


def version_before(manifest_path: str, endpoint: str | None) -> str | None:
    """The newest manifest version before `manifest_path`, in its directory, or `None`."""
    from forebay import _manifest as M

    directory, _, name = manifest_path.rpartition("/")
    number = int(name.removeprefix("v").partition(".")[0])
    older = [v for v in M.versions(directory, endpoint) if v < number]
    return M.version_path(directory, older[-1]) if older else None


def written_to(
    manifest_dir: str | os.PathLike[str], root_dir: str | os.PathLike[str] | None
) -> tuple[str, str | None]:
    """The indexers' `(dataset_uri, out)` for a manifest in `manifest_dir` of files in `root_dir`.

    Both are absolute, or URLs. `dataset_uri` is what relative paths start from and `out` the
    `_forebay` directory the manifest is published to, `None` when that is the dataset's own
    (`root_dir` `None` or `manifest_dir`)."""
    from forebay._paths import location, path_str

    if not isinstance(manifest_dir, (str, os.PathLike)):
        raise TypeError(
            "manifest_dir, the first argument, is where the manifest is written, not a "
            f"{type(manifest_dir).__name__}: pass the files or the table second"
        )
    manifest_dir = path_str(manifest_dir)
    root_dir = None if root_dir is None else path_str(root_dir)
    if root_dir is None or location(root_dir).rstrip("/\\") == location(manifest_dir).rstrip("/\\"):
        return location(manifest_dir), None
    sep = "/" if "://" in manifest_dir else os.sep
    return location(root_dir), location(manifest_dir).rstrip("/\\") + sep + "_forebay"


def resolver(
    manifest_dir: str | os.PathLike[str], root_dir: str | os.PathLike[str] | None
) -> Callable[[str], str]:
    """What makes a caller's paths and patterns absolute, one at a time.

    An absolute path or a URL is returned as it is. A relative one starts from `root_dir`, or from
    the working directory without it. The manifest records the absolute path, so it reads the same
    files from any working directory.

    Args:
        manifest_dir: Where the manifest is written, for the messages.
        root_dir: The caller's `root_dir=`.

    Returns:
        The function of one path. For the first relative path, it raises FileNotFoundError when the
        file is in `manifest_dir` and not in the working directory, and ValueError when
        `manifest_dir` is a URL and `root_dir` is `None`."""
    from forebay._paths import location, path_str

    base = None if root_dir is None else location(root_dir).rstrip("/\\")
    checked = False

    def resolve(path: str) -> str:
        nonlocal checked
        if "://" in path or os.path.isabs(path):
            return path
        if path.startswith("~"):
            return location(path)
        if base is not None:
            return base + "/" + path
        found = location(path)
        if not checked:
            checked = True
            root = path_str(manifest_dir)
            if "://" in root and not root.startswith("file://"):
                raise ValueError(
                    f"{path!r}: a relative path starts from the working directory, and the "
                    f"manifest is of files in {root}'s store: pass root_dir= with the prefix that "
                    "the paths start from, or full URLs"
                )
            if not os.path.exists(found) and os.path.exists(os.path.join(location(root), path)):
                raise FileNotFoundError(
                    f"{path!r} is not in the working directory ({os.getcwd()}), where relative "
                    f"paths start, but it is in {root!r}: pass root_dir={root!r}"
                )
        return found

    return resolve


def no_match(where: str, given: str, pattern: str, dest: str | os.PathLike[str]) -> ValueError:
    """The error for a pattern that matches no files, which names the directory searched.

    Args:
        where: The function, such as `"forebay.index.files"`.
        given: The pattern as the caller wrote it.
        pattern: The pattern made absolute.
        dest: Where the manifest or dataset goes."""
    from forebay._output import swapped
    from forebay.index._template import glob_root

    root = glob_root(pattern.replace(os.sep, "/")).rstrip("/") or "/"
    hint = "" if os.path.exists(root) else swapped(where, dest, given)
    return ValueError(f"{where}: no files match {given!r}, searched from {root}{hint}")


def indexed(
    dataset_uri: str,
    manifest_path: str,
    rows: int,
    columns: tuple[str, ...],
    out: str | None,
    endpoint: str | None,
) -> Indexed:
    """The `Indexed` of a manifest published for `dataset_uri`.

    It is published to `out`, a `_forebay` directory, when given."""
    from forebay import Dataset, log

    root = dataset_uri
    if out is not None:
        o = out.rstrip("/\\") if "://" not in out else out.rstrip("/")
        # (a local path may use either separator on Windows; the root keeps the caller's spelling)
        root = (
            o[: -len("_forebay")].rstrip("/\\")
            if os.path.basename(o) == "_forebay" or o.endswith("/_forebay")
            else o
        )
    log._emit(log.Level.INFO, "index", f"{int(rows):,} rows indexed in {root}")
    return Indexed(
        Dataset(root, endpoint=endpoint),
        manifest_path,
        int(rows),
        tuple(columns),
        version_before(manifest_path, endpoint),
    )
