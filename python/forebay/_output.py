"""Where a dataset's writer puts its files, so that a replace never touches the dataset it replaces.

Every write names its files after itself (`data/part-<id>-00000.arrow`, `data/tokens-<id>/`,
`data/images-<id>.bin`), so the files of the dataset that is there stay as they are until the new
manifest is published. Only then are they deleted. A write that fails or is interrupted deletes its
own files. One that is killed leaves them: no manifest names them, so nothing reads them, and
`forebay.Dataset.prune` deletes them.
"""

from __future__ import annotations

import os
import re
import shutil
from collections.abc import Callable, Iterable

from forebay import _manifest as M, _table
from forebay._indexed import Indexed
from forebay._paths import location, path_str

#: The names, below `data/`, of the files that writers and `forebay.prime` make. A user's own files
#: can be in a directory of that name too, indexed in place, and are never deleted.
WRITTEN = re.compile(
    r"(?:(?P<id>(?:part|tokens|images)-[0-9a-f]{16})(?:[-./]|$)"
    r"|part-\d{5}\.arrow$|[0-9a-f]{16}-\d{5}\.arrow$)"
)
#: What forebay writes at the top of a dataset's directory.
_OWN = {"_forebay", "_forebay_media", "_grid", "labels", "data"}


def exists(dataset_dir: str, endpoint: str | None = None) -> bool:
    """Whether there is a dataset at `dataset_dir`."""
    try:
        M.read_meta(f"{dataset_dir.rstrip('/')}/_forebay", endpoint)
    except (FileNotFoundError, ValueError):
        return False
    return True


def is_written(dir_: str, name: str) -> bool:
    """Whether the entry `name` of the local directory `dir_` is forebay's, not a user's file."""
    if name in ("_forebay", "_forebay_media"):
        return True
    full = os.path.join(dir_, name)
    return (
        name == "data"
        and os.path.isdir(full)
        and any(WRITTEN.match(f) is not None for f in os.listdir(full))
    )


def _leftovers(root: str) -> bool:
    """Whether a directory without a dataset holds only what a killed write left."""
    names = set(os.listdir(root))
    data = os.path.join(root, "data")
    return names <= _OWN and (
        "data" not in names or all(WRITTEN.match(f) is not None for f in os.listdir(data))
    )


def _is_packed(root: str, endpoint: str | None) -> bool:
    """Whether the current version of the dataset at `root` names files that forebay wrote there.

    That is so for a dataset of `forebay.ingest`, `forebay.writer` or `forebay.prime`, and not for
    one indexed in place."""
    base = f"{root}/_forebay"
    try:
        version = M.current(base, endpoint)
        meta = M.read_meta(version, endpoint)
        names = [str(o) for o in _table.read(f"{version}/objects.arrow", endpoint)["path"]]
    except (FileNotFoundError, ValueError):
        return False
    data = f"{M._slashes_local(root)}/data/"
    for o in M.objects_at(names, str(meta["dataset_uri"]), root):
        uri = M._object_uri(root, o)
        if uri.startswith(data) and WRITTEN.match(uri[len(data) :]):
            # (the files of a manifest written elsewhere are not here)
            return M.sizes_of_present([uri], endpoint)[0] is not None
    return False


class Reindex:
    """The place an index is written to: a new version of the dataset there, if there is one.

    A dataset indexed in place gets a version more. One whose files forebay wrote would lose them
    with its manifest, so it is refused, or with `overwrite` replaced as `Output` does: its files
    are deleted once the new version is there, unless that names them.

    Args:
        where: The function, for messages.
        manifest_dir: Where the manifest is written.
        overwrite: Replace a dataset of files that forebay wrote.
        endpoint: The URL of an S3-compatible service.

    Raises:
        FileExistsError: There is such a dataset, and `overwrite` is false."""

    def __init__(
        self,
        where: str,
        manifest_dir: str | os.PathLike[str],
        overwrite: bool,
        endpoint: str | None = None,
    ) -> None:
        self.root, self.endpoint = _root(manifest_dir), endpoint
        self.packed = _is_packed(self.root, endpoint)
        if self.packed and not overwrite:
            raise FileExistsError(
                f"{where}: {self.root} holds a dataset with files of its own, which "
                "forebay.ingest, forebay.writer or forebay.prime wrote. Write the manifest to "
                "another directory (overwrite=True replaces the dataset and deletes its files)"
            )

    def done(self, made: Indexed) -> Indexed:
        """`made`, the index just published, with the files of the dataset it replaced deleted."""
        if self.packed:
            _delete_before(self.root, made.manifest_path, self.endpoint)
        return made


def _delete_before(root: str, version: str, endpoint: str | None) -> None:
    """Delete the versions of a replaced dataset before `version`, and their files.

    A failure to delete is logged: the new dataset is complete, and `Dataset.prune` deletes what is
    left."""
    from forebay import log

    try:
        M.prune(root, endpoint=endpoint, before=version)
    except Exception as e:  # noqa: BLE001
        log._emit(
            log.Level.WARNING,
            "ingest",
            f"the dataset at {root} is replaced, but files of the old one are left: {e}",
        )


def swapped(where: str, dest: str | os.PathLike[str], given: str) -> str:
    """What to add to the message that `given` does not exist, when the arguments are swapped.

    That is likely when `dest`, where the dataset goes, is there and is not a dataset."""
    root = location(dest)
    if "://" in root or not os.path.exists(root) or exists(root):
        return ""
    if os.path.isdir(root) and not os.listdir(root):
        return ""
    return f". The output directory comes first: {where}({given!r}, {path_str(dest)!r})"


def _root(dataset_dir: str | os.PathLike[str]) -> str:
    root = location(dataset_dir)
    return root.rstrip("/") if "://" in root else root


def check_output(
    where: str,
    dataset_dir: str | os.PathLike[str],
    overwrite: bool,
    endpoint: str | None = None,
    sources: Iterable[str] = (),
) -> None:
    """Refuse a directory that a dataset should not be written to.

    An object store has prefixes, not directories, so there only an existing dataset is refused.

    Args:
        where: The function, for messages.
        dataset_dir: Where the dataset is to be written.
        overwrite: Whether it may replace a dataset that is there.
        endpoint: The URL of an S3-compatible service.
        sources: The local files and directories that are read, which the dataset may not overlap.

    Raises:
        FileExistsError: There is a dataset and `overwrite` is false, or a local directory holds
            files that are not a dataset's.
        ValueError: `dataset_dir` is, holds or is inside a source."""
    root = _root(dataset_dir)
    if "://" not in root:
        if os.path.exists(root) and not os.path.isdir(root):
            raise FileExistsError(f"{where}: {root} is a file, not a directory to write to")
        real = os.path.realpath(root)
        for s in sources:
            src = os.path.realpath(s)
            if real == src:
                raise ValueError(
                    f"{where}: {root} is both what is read and where the dataset is written: "
                    "write it to another directory"
                )
            if src.startswith(real + os.sep) or (
                os.path.isdir(src) and real.startswith(src + os.sep)
            ):
                raise ValueError(
                    f"{where}: one of {root}, where the dataset is written, and {s}, which is "
                    "read, is inside the other: write the dataset elsewhere"
                )
    if exists(root, endpoint):
        if not overwrite:
            raise FileExistsError(
                f"{where}: {root} already holds a dataset (overwrite=True replaces it)"
            )
    elif "://" not in root and os.path.isdir(root) and os.listdir(root) and not _leftovers(root):
        raise FileExistsError(
            f"{where}: {root} holds files and is not a forebay dataset: write to a new or empty "
            "directory"
        )


class Output:
    """One write of a dataset: a context manager that deletes the write's files if it fails.

    Args:
        where: The function, for messages.
        dataset_dir: Where the dataset is written.
        overwrite: Replace a dataset that is there.
        endpoint: The URL of an S3-compatible service.

    Raises:
        FileExistsError: As `check_output`."""

    def __init__(
        self,
        where: str,
        dataset_dir: str | os.PathLike[str],
        overwrite: bool,
        endpoint: str | None = None,
    ) -> None:
        check_output(where, dataset_dir, overwrite, endpoint)
        self.where, self.overwrite, self.endpoint = where, overwrite, endpoint
        self.root = _root(dataset_dir)
        self.local = "://" not in self.root
        #: This write's name, which each of its files has.
        self.id = os.urandom(8).hex()
        self.objects: list[str] = []
        self._made = self.local and not os.path.exists(self.root)

    def path(self, kind: str, suffix: str) -> str:
        """The path of a new file, or directory, of this write."""
        if self.local:
            os.makedirs(os.path.join(self.root, "data"), exist_ok=True)
        p = f"{self.root}/data/{kind}-{self.id}{suffix}"
        self.objects.append(p)
        return p

    def before_publish(self) -> None:
        """Check again that no other writer made the dataset since.

        Other files that appeared in the directory meanwhile, such as a log, do not matter.

        Raises:
            FileExistsError: One did, and `overwrite` is false."""
        if not self.overwrite and exists(self.root, self.endpoint):
            raise FileExistsError(
                f"{self.where}: {self.root} already holds a dataset, written since this write "
                "began (overwrite=True replaces it)"
            )

    def publish(self, make: Callable[[], Indexed]) -> Indexed:
        """What `make` publishes, a manifest of this write's files, with the old dataset deleted."""
        self.before_publish()
        made = make()
        self.published(made.manifest_path)
        return made

    def published(self, version: str) -> None:
        """Delete the versions before `version`, the manifest just published, and their files."""
        if self.overwrite:
            _delete_before(self.root, version, self.endpoint)

    def discard(self) -> None:
        """Delete this write's files, unless a manifest that names them was published."""
        try:
            if self._named():
                return
        except Exception:  # noqa: BLE001
            # (without knowing, keep them)
            return
        for p in self.objects:
            if self.local and os.path.isdir(p):
                shutil.rmtree(p, ignore_errors=True)
                continue
            try:
                _table.delete(p, self.endpoint)
            except (OSError, RuntimeError, ValueError):
                pass
        if self.local:
            made = [self.root] if self._made else []
            for d in ("data", "_forebay/staging", "_forebay"):
                made.insert(0, os.path.join(self.root, d))
            for d in sorted(made, key=len, reverse=True):
                try:
                    os.rmdir(d)
                except OSError:
                    pass

    def _named(self) -> bool:
        base = f"{self.root}/_forebay"
        try:
            names = [p for p, _ in _table.listing(base, self.endpoint)]
        except FileNotFoundError:
            return False
        return any(
            self.id in str(o)
            for n in names
            if M.PENSTOCK.match(n)
            for o in _table.read(f"{base}/{n}/objects.arrow", self.endpoint)["path"]
        )

    def __enter__(self) -> Output:
        return self

    def __exit__(self, kind: object, *_: object) -> None:
        if kind is not None:
            self.discard()
