"""Replacing a dataset: the old one loads until the new one is published, whatever stops the write,
and a user's own files are never deleted."""

import datetime
import json
import os
import struct
import tarfile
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
        # (a local object's name lacks its leading "/"; on Windows it starts with the drive)
        name = objects[int(o)]
        with open(name if os.path.isabs(name) else "/" + name, "rb") as f:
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


def _sources(d: Path) -> dict[str, Callable[..., forebay.index.Indexed]]:
    """A call of each index function, by its name, that takes the directory of the manifest."""
    (d / "in").mkdir()
    (d / "in" / "a.txt").write_text("one\ntwo\n")
    with tarfile.open(d / "in" / "a.tar", "w") as t:
        t.add(d / "in" / "a.txt", "0.bin")
    np.arange(64, dtype=np.uint16).tofile(d / "in" / "a.bin")
    (d / "in" / "a.tfrecord").write_bytes(struct.pack("<Q", 4) + bytes(12))
    z = d / "in" / "z"
    z.mkdir()
    codecs = [{"name": "bytes", "configuration": {"endian": "little"}}]
    meta = {
        "zarr_format": 3, "node_type": "array", "shape": [4], "data_type": "int16",
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [4]}},
        "chunk_key_encoding": {"name": "default"}, "fill_value": 0, "codecs": codecs,
    }  # fmt: skip
    (z / "zarr.json").write_text(json.dumps(meta))
    (z / "c").mkdir()
    np.zeros(4, np.int16).tofile(z / "c" / "0")
    parts = [forebay.index.table(d / f"part{i}", {"y": [i]}).dataset for i in range(2)]
    ix, raw = forebay.index, forebay.index.TokenFormat.RAW
    return {
        "files": lambda o, **k: ix.files(o, [d / "in" / "a.txt"], column="x", **k),
        "table": lambda o, **k: ix.table(o, {"y": [1]}, **k),
        "shards": lambda o, **k: ix.shards(o, d / "in", **k),
        "tokens": lambda o, **k: ix.tokens(
            o, [d / "in" / "a.bin"], format=raw, dtype=forebay.DType.UINT16, **k
        ),
        "lines": lambda o, **k: ix.lines(o, [d / "in" / "a.txt"], **k),
        "tfrecord": lambda o, **k: ix.tfrecord(o, [d / "in" / "a.tfrecord"], **k),
        "zarr": lambda o, **k: ix.zarr(o, d / "in", "z", **k),
        "union": lambda o, **k: ix.union(o, parts, names=["a", "b"], **k),
    }


NAMES = ["files", "table", "shards", "tokens", "lines", "tfrecord", "zarr", "union"]


@pytest.mark.parametrize("name", NAMES)
def test_an_index_does_not_take_the_place_of_a_written_dataset(name: str, tmp_path: Path) -> None:
    index = _sources(tmp_path)[name]
    ds = tmp_path / "ds"
    first = _blob(ds, 1)
    assert first.replaced is None
    old, before = _files(ds), _bytes(ds)
    with pytest.raises(FileExistsError, match=rf"index\.{name}: .*holds a dataset with files"):
        index(ds)
    assert _files(ds) == old and _bytes(ds) == before
    made = index(ds, overwrite=True)
    assert not [f for f in old if (ds / f).exists()]
    assert made.replaced == first.manifest_path and len(forebay.Dataset(ds)) == made.rows
    # An indexed dataset gets a new version, and keeps the one before.
    again = index(ds)
    assert again.replaced == made.manifest_path and Path(made.manifest_path).exists()


def test_a_primed_dataset_is_one_with_files_of_its_own(tmp_path: Path) -> None:
    ds = _blob(tmp_path / "a", 1).dataset
    forebay.prime(ds, str(tmp_path / "p"))
    with pytest.raises(FileExistsError, match="holds a dataset with files of its own"):
        forebay.index.table(tmp_path / "p", {"y": [1]})


def test_an_index_of_a_datasets_own_files_keeps_them(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    _tokens(ds, 3)
    (shard,) = ds.glob("data/tokens-*/*.bin")
    forebay.index.tokens(ds, [shard], overwrite=True)
    assert shard.exists() and _bytes(ds)
    # A union into the place of one of its datasets.
    _blob(tmp_path / "a", 1)
    _blob(tmp_path / "b", 2)
    parts = [forebay.Dataset(tmp_path / c) for c in "ab"]
    want = _bytes(tmp_path / "a") + _bytes(tmp_path / "b")
    forebay.index.union(tmp_path / "a", parts, names=["a", "b"], overwrite=True)
    assert sorted(_bytes(tmp_path / "a")) == sorted(want)


def test_a_manifest_of_a_written_datasets_files_elsewhere_is_only_an_index(tmp_path: Path) -> None:
    ds = tmp_path / "ds"
    _blob(ds, 1)
    old = _files(ds)
    files = sorted((ds / "data").iterdir())
    for _ in range(2):
        forebay.index.files(tmp_path / "m", files, column="x", root_dir=ds)
    assert _files(ds) == old


def test_a_union_of_one_dataset_is_an_error(tmp_path: Path) -> None:
    ds = forebay.index.table(tmp_path / "a", {"y": [1]}).dataset
    with pytest.raises(ValueError, match="A union is of two or more"):
        forebay.index.union(tmp_path / "u", [ds], names=["a"])
