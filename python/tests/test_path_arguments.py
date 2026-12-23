"""Every path argument takes a string or a `pathlib.Path`."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import forebay


def _npy(d: Path, n: int = 4) -> list[Path]:
    d.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        np.save(d / f"{i}.npy", np.full((2,), i, np.float32))
    return sorted(d.glob("*.npy"))


def test_index_files_and_dataset(tmp_path: Path) -> None:
    paths = _npy(tmp_path / "x")
    by_list = forebay.index.files(tmp_path / "a", paths, column="x")
    by_pattern = forebay.index.files(tmp_path / "b", tmp_path / "x" / "*.npy", column="x")
    assert forebay.row_keys(by_list.dataset) == forebay.row_keys(by_pattern.dataset)
    ds = forebay.Dataset(tmp_path / "a")
    assert ds == by_list.dataset == forebay.Dataset(str(tmp_path / "a"))
    assert isinstance(ds.dataset_dir, str)


def test_index_table(tmp_path: Path) -> None:
    paths = _npy(tmp_path / "x")
    by_value = forebay.index.table(
        tmp_path / "a", {"x": paths}, file_columns={"x": forebay.index.File()}
    )
    names = {"x": [Path(p.name) for p in paths]}
    in_dir = forebay.index.File(files_dir=tmp_path / "x")
    relative = forebay.index.table(tmp_path / "b", names, file_columns={"x": in_dir})
    both = forebay.index.table(
        tmp_path / "c", names, file_columns={"x": forebay.index.File()}, files_dir=tmp_path / "x"
    )
    assert by_value.rows == relative.rows == both.rows == 4
    for ix in (by_value, relative, both):
        plan = forebay.Plan(ix.dataset, global_batch_size=4, shuffle=forebay.Shuffle.NONE)
        _, batch = next(forebay.Pipeline(plan, forebay.Tensor("x", shape=(2,))).epoch(0))
        assert batch["x"][:, 0].tolist() == [0, 1, 2, 3]


def test_index_a_table_file(tmp_path: Path) -> None:
    (tmp_path / "t.csv").write_text("x\n1\n2\n")
    assert forebay.index.table(tmp_path / "ds", rows_path=tmp_path / "t.csv").rows == 2


def test_tokens_lines_and_union(tmp_path: Path) -> None:
    np.save(tmp_path / "t.npy", np.arange(64, dtype=np.uint16))
    (tmp_path / "l.jsonl").write_text('{"a": 1}\n')
    assert forebay.index.tokens(tmp_path / "t", tmp_path / "t.npy").rows == 1
    assert forebay.index.tokens(tmp_path / "t2", [tmp_path / "t.npy"]).rows == 1
    a = forebay.index.lines(tmp_path / "l", [tmp_path / "l.jsonl"])
    b = forebay.index.lines(tmp_path / "l2", tmp_path / "*.jsonl")
    assert forebay.index.union(tmp_path / "u", [a.dataset, b.dataset]).rows == 2


def test_write_prime_and_tuning(tmp_path: Path) -> None:
    batch = {"x": np.zeros((4, 2), np.float32)}
    schema = {"x": forebay.writer.Tensor(np.float32, (2,))}
    assert forebay.writer.write(tmp_path / "w", schema, [batch]).rows == 4
    forebay.prime(forebay.Dataset(tmp_path / "w"), tmp_path / "p", temp_dir=tmp_path)
    assert len(forebay.Dataset(tmp_path / "p")) == 4
    tuning = forebay.Tuning(io=forebay.tuning.IO(cache_mb=64, cache_dir=tmp_path / "cache"))
    tuning.save(tmp_path / "tuning.json")
    assert forebay.Tuning.load(tmp_path / "tuning.json") == tuning


def test_a_url_in_a_path(tmp_path: Path) -> None:
    from pathlib import PurePosixPath

    with pytest.raises(ValueError, match="cannot hold a URL; pass the URL as a string"):
        forebay.Dataset(PurePosixPath("s3://bucket/train"))
    with pytest.raises(ValueError, match="cannot hold a URL"):
        forebay.index.files(PurePosixPath("s3://bucket/train"), tmp_path / "*.jpg")
