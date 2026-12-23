"""A listed relative path starts from the working directory, or from `files_dir=`."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay

Index = Callable[..., forebay.index.Indexed]


def _npy(d: Path, n: int = 2) -> None:
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        np.save(d / f"{i}.npy", np.full((2,), i, np.float32))


def _values(ds: forebay.Dataset) -> list[float]:
    plan = forebay.Plan(ds, global_batch_size=2, shuffle=forebay.Shuffle.NONE)
    _, batch = next(forebay.Pipeline(plan, forebay.Tensor("x", shape=(2,))).to_numpy().epoch(0))
    return list(batch["x"][:, 0])


def _files(ds: str, paths: list[str], **kw: Any) -> forebay.index.Indexed:
    return forebay.index.files(ds, paths, column="x", **kw)


def _table(ds: str, paths: list[str], **kw: Any) -> forebay.index.Indexed:
    return forebay.index.table(ds, {"x": paths}, file_columns={"x": forebay.index.File()}, **kw)


def _file_dir(ds: str, paths: list[str], files_dir: str | None = None) -> forebay.index.Indexed:
    spec = forebay.index.File(files_dir=files_dir)
    return forebay.index.table(ds, {"x": paths}, file_columns={"x": spec})


@pytest.mark.parametrize("index", [_files, _table, _file_dir])
def test_files_from_the_working_directory_or_files_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, index: Index
) -> None:
    _npy(tmp_path / "a" / "x")
    (tmp_path / "b").mkdir()
    monkeypatch.chdir(tmp_path / "a")
    here = index("ds", ["x/0.npy", "x/1.npy"])
    there = index("ds2", ["0.npy", "1.npy"], files_dir="x")
    # The manifests read the same files from another working directory.
    root = tmp_path / "a"
    monkeypatch.chdir(tmp_path / "b")
    for ix, d in ((here, "ds"), (there, "ds2")):
        assert _values(ix.dataset) == _values(forebay.Dataset(root / d)) == [0, 1]
        assert all(os.path.isabs(k) for k in forebay.row_keys(ix.dataset))


@pytest.mark.parametrize("index", [_files, _table])
def test_a_path_that_starts_from_the_dataset_names_the_fix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, index: Index
) -> None:
    _npy(tmp_path / "ds" / "x")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match=r"it is in 'ds': pass files_dir='ds'"):
        index("ds", ["x/0.npy", "x/1.npy"])
    assert _values(index("ds", ["x/0.npy", "x/1.npy"], files_dir="ds").dataset) == [0, 1]


def test_a_moved_dataset_reads_its_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The manifest's directory can move: it names the files by absolute path."""
    _npy(tmp_path / "x")
    monkeypatch.chdir(tmp_path)
    _files("ds", ["x/0.npy", "x/1.npy"])
    os.rename("ds", "moved")
    assert _values(forebay.Dataset("moved")) == [0, 1]


def test_lists_of_text_and_token_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "d").mkdir()
    np.save(tmp_path / "d" / "t.npy", np.arange(64, dtype=np.uint16))
    (tmp_path / "d" / "l.jsonl").write_text('{"a": 1}\n')
    monkeypatch.chdir(tmp_path)
    for index, name in ((forebay.index.tokens, "t.npy"), (forebay.index.lines, "l.jsonl")):
        assert index(f"{name}-1", [f"d/{name}"]).rows == 1
        assert index(f"{name}-2", [name], files_dir="d").rows == 1
        with pytest.raises(FileNotFoundError, match="pass files_dir='d'"):
            index("d", [name])


def test_a_file_that_lists_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _npy(tmp_path / "x")
    monkeypatch.chdir(tmp_path)
    Path("files.txt").write_text("x/0.npy\nx/1.npy\n")
    ix = forebay.index.files("ds", "files.txt", column="x")
    assert _values(ix.dataset) == [0, 1]


def test_a_relative_path_beside_a_remote_manifest() -> None:
    with pytest.raises(ValueError, match="starts from the working directory.*pass files_dir="):
        _files("s3://bucket/ds", ["x/0.npy"])
