"""Replacing a dataset: the old one loads until the new one is published, whatever stops the write,
and a user's own files are never deleted."""

import datetime
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay
from forebay import _manifest, ingest, writer

Make = Callable[..., forebay.index.Indexed]


def _blob(ds: Path, value: int, n: int = 3, stop: bool = False, **kw: Any) -> Any:
    def batches() -> Iterator[dict[str, Any]]:
        for i in range(n):
            if stop and i == n - 1:
                raise KeyboardInterrupt
            yield {"x": [np.full(4, value, np.float32)], "y": [value]}

    schema = {"x": writer.Tensor(forebay.DType.FLOAT32, (4,)), "y": np.int64}
    return writer.write(ds, schema, batches(), group_rows=1, file_mb=0, **kw)


def _loader(ds: Path, value: int, stop: bool = False, **kw: Any) -> Any:
    def rows() -> Iterator[dict[str, Any]]:
        yield {"x": np.full(4, value, np.float32), "y": value}
        if stop:
            raise KeyboardInterrupt

    schema = {"x": writer.Tensor(forebay.DType.FLOAT32, (4,)), "y": np.int64}
    return ingest.from_loader(ds, rows(), schema, check=0, **kw)


def _tokens(ds: Path, value: int, stop: bool = False, **kw: Any) -> Any:
    def rows() -> Iterator[dict[str, Any]]:
        yield {"tokens": np.full(16, value)}
        if stop:
            raise KeyboardInterrupt

    schema = {"tokens": writer.Tokens(forebay.DType.UINT16)}
    return ingest.from_loader(ds, rows(), schema, check=0, **kw)


def _volumes(ds: Path, value: int, stop: bool = False, **kw: Any) -> Any:
    def cases() -> Iterator[Any]:
        yield np.full((4, 4, 4), value, np.int16), np.ones((4, 4, 4), np.uint8)
        if stop:
            raise KeyboardInterrupt

    return ingest.volumes(ds, cases(), chunk=4, rows_per_batch=1, **kw)


def _bytes(ds: Path) -> list[bytes]:
    """Each row's bytes of every blob column, read as the manifest names them."""
    d = forebay.Dataset(ds)
    rows, objects, _ = _manifest.read_manifest(d.dataset_dir)
    out = []
    cols = [c[: -len("_len")] for c in rows if c.endswith("_len")]
    for c in cols:
        obj = rows.get(f"{c}_object", np.zeros(len(rows[f"{c}_len"]), np.int64))
        out += _read(objects, obj, rows[f"{c}_offset"], rows[f"{c}_len"])
    assert out
    return out


def _read(objects: list[str], obj: Any, off: Any, n: Any) -> list[bytes]:
    out = []
    for o, a, k in zip(np.asarray(obj), np.asarray(off), np.asarray(n)):
        with open("/" + objects[int(o)], "rb") as f:
            f.seek(int(a))
            data = f.read(int(k))
        assert len(data) == k
        out.append(data)
    return out


def _files(ds: Path) -> set[str]:
    return {str(p.relative_to(ds)) for p in ds.rglob("*") if p.is_file() and p.suffix != ".claim"}


MAKERS = [_blob, _loader, _tokens, _volumes]


@pytest.mark.parametrize("make", MAKERS)
def test_a_replace_deletes_the_old_files_after_the_new_manifest(make: Make, tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    make(ds, 1)
    old, before = _files(ds), _bytes(ds)
    with pytest.raises(FileExistsError, match="already holds a dataset"):
        make(ds, 2)
    assert _files(ds) == old and _bytes(ds) == before
    made = make(ds, 2, overwrite=True)
    assert not old & _files(ds) and _bytes(ds) != before
    assert made.manifest_path == _manifest.current(str(ds / "_forebay"))
    assert len(list((ds / "_forebay").glob("*.penstock"))) == 1


@pytest.mark.parametrize("make", MAKERS)
@pytest.mark.parametrize("at", ["reading", "manifest", "publish"])
def test_an_interrupted_replace_leaves_the_old_dataset(
    make: Make, at: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = tmp_path / "ds"
    make(ds, 1)
    old, before = _files(ds), _bytes(ds)

    def boom(*_: Any, **__: Any) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        if at != "reading":
            m.setattr(_manifest, "stage_manifest" if at == "manifest" else "publish", boom)
        with pytest.raises(KeyboardInterrupt):
            make(ds, 2, overwrite=True, stop=at == "reading")
    assert _bytes(ds) == before
    assert {f for f in _files(ds) if "staging" not in f} == old
    # The next attempt succeeds.
    make(ds, 2, overwrite=True)
    assert _bytes(ds) != before


@pytest.mark.parametrize("make", MAKERS)
def test_an_interrupt_after_the_manifest_keeps_the_new_dataset(
    make: Make, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = tmp_path / "ds"
    make(ds, 1)
    before = _bytes(ds)

    def boom(*_: Any, **__: Any) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(_manifest, "prune", boom)
        with pytest.raises(KeyboardInterrupt):
            make(ds, 2, overwrite=True)
    now = _bytes(ds)
    assert now != before
    # The old files are what the next prune deletes.
    forebay.Dataset(ds).prune(min_age=datetime.timedelta(0))
    assert _bytes(ds) == now and len(list((ds / "_forebay").glob("*.penstock"))) == 1


@pytest.mark.parametrize("make", MAKERS)
def test_a_failed_first_write_leaves_no_directory(make: Make, tmp_path: Path) -> None:
    with pytest.raises(KeyboardInterrupt):
        make(tmp_path / "ds", 1, stop=True)
    assert not (tmp_path / "ds").exists()


def test_what_a_killed_write_left_is_not_read_and_goes_when_old(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    w = writer.Writer(ds, {"x": writer.Blob()}, group_rows=1, file_mb=0)
    w.write({"x": [b"left"]})
    del w
    (left,) = (ds / "data").iterdir()
    # Not a dataset, and no user's files either: a new write takes the directory.
    _blob(ds, 1)
    assert left.exists() and b"left" not in _bytes(ds)
    # It could be a running write's, until it is a day old.
    now = datetime.timedelta(0)
    forebay.Dataset(ds).prune(min_age=now)
    assert left.exists()
    os.utime(left, (0, 0))
    before = _bytes(ds)
    assert [str(left)] == [os.path.normpath(u) for u, _ in forebay.Dataset(ds).prune(min_age=now)]
    assert not left.exists() and _bytes(ds) == before


def test_another_writer_first_is_an_error_without_overwrite(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    first = writer.Writer(ds, {"x": writer.Blob()})
    first.write({"x": [b"first"]})
    _blob(ds, 7)
    before = _bytes(ds)
    with pytest.raises(FileExistsError):
        with first:
            pass
    assert _bytes(ds) == before


def test_a_users_files_below_data_are_never_deleted(tmp_path: Path) -> None:
    """Files indexed in place may be in a directory named data beside the manifest."""
    ds = tmp_path / "project"
    (ds / "data").mkdir(parents=True)
    mine = ds / "data" / "0.npy"
    np.save(mine, np.zeros(4, np.float32))
    for _ in range(2):
        forebay.index.files(ds, str(ds / "data" / "*.npy"), column="x")
    forebay.index.table(ds, {"y": [1]})
    forebay.Dataset(ds).prune(min_age=datetime.timedelta(0))
    assert mine.exists()
    forebay.index.files(ds, [mine], column="x")
    _blob(ds, 1, overwrite=True)
    assert mine.exists() and _bytes(ds)


def test_a_moved_datasets_files_are_deleted_where_they_are(tmp_path: Path) -> None:
    _blob(tmp_path / "a", 1)
    (tmp_path / "a").rename(tmp_path / "b")
    old = _files(tmp_path / "b")
    _blob(tmp_path / "b", 2, overwrite=True)
    assert not old & _files(tmp_path / "b")


@pytest.mark.parametrize(
    ("dest", "source", "match"),
    [
        ("src", "src", "both what is read and where"),
        ("src/out", "src", "inside the other"),
        (".", "src", "inside the other"),
        ("mine", "src", "is not a forebay dataset"),
        ("mine/notes.txt", "src", "is a file"),
    ],
)
def test_a_destination_that_could_harm_files_is_refused(
    dest: str, source: str, match: str, tmp_path: Path
) -> None:
    (tmp_path / "src" / "c").mkdir(parents=True)
    (tmp_path / "src" / "c" / "0.jpg").write_bytes(b"\xff\xd8\xff")
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine" / "notes.txt").write_text("x")
    before = _files(tmp_path)
    for overwrite in (False, True):
        with pytest.raises((ValueError, FileExistsError), match=match):
            ingest.images(tmp_path / dest, tmp_path / source, overwrite=overwrite)
    assert _files(tmp_path) == before


def test_swapped_arguments_are_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "src" / "c").mkdir(parents=True)
    (tmp_path / "src" / "c" / "0.npy").write_bytes(b"x")
    calls: list[Callable[[], object]] = [
        lambda: ingest.images("src", "out"),
        lambda: ingest.video("src", "out"),
        lambda: forebay.index.files("src", ["out"]),
        lambda: forebay.index.files("src", "out/*.jpg"),
        lambda: ingest.tokenize("src", "out/*.txt", "t"),
    ]
    for call in calls:
        with pytest.raises((ValueError, OSError), match="output directory comes first"):
            call()
    # Beside its data a manifest is in its place: the pattern is what is wrong.
    with pytest.raises(ValueError) as e:
        forebay.index.files("src", "src/**/*.jpg")
    assert "comes first" not in str(e.value)


def test_forebays_own_files_are_no_input(tmp_path: Path) -> None:
    src = tmp_path / "src"
    (src / "cat").mkdir(parents=True)
    jpeg = b"\xff\xd8\xff\xc0\x00\x11\x08\x00\x08\x00\x08\x03" + b"." * 20
    (src / "cat" / "0.jpg").write_bytes(jpeg)
    forebay.index.files(src, str(src / "*" / "*.jpg"))
    assert ingest.images(tmp_path / "in", src).rows == 1
    assert forebay.index.files(tmp_path / "m", str(src / "**" / "*")).rows == 1


@pytest.mark.parametrize("overwrite", [False, True])
def test_a_file_that_appears_during_a_write_does_not_stop_it(
    tmp_path: Path, overwrite: bool
) -> None:
    """A log or a file manager's file beside the dataset: the write is published, and it stays."""
    ds = tmp_path / "ds"

    def batches() -> Iterator[dict[str, Any]]:
        yield {"x": [1]}
        (ds / "ingest.log").write_text("hi")
        yield {"x": [2]}

    # (the directory is there before the write, as a shell's redirection into it needs)
    ds.mkdir()
    writer.write(ds, {"x": np.int64}, batches(), overwrite=overwrite)
    assert len(forebay.Dataset(ds)) == 2
    assert (ds / "ingest.log").read_text() == "hi"


def test_a_dataset_published_during_a_write_is_not_replaced(tmp_path: Path) -> None:
    ds = tmp_path / "ds"

    def batches() -> Iterator[dict[str, Any]]:
        yield {"x": [1]}
        writer.write(ds, {"x": np.int64}, iter([{"x": [7, 8, 9]}]))
        yield {"x": [2]}

    with pytest.raises(FileExistsError, match="written since this write began"):
        writer.write(ds, {"x": np.int64}, batches())
    assert len(forebay.Dataset(ds)) == 3
