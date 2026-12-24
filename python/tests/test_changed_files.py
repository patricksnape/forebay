"""Local files that changed after they were indexed: one of another size fails, and another time
warns."""

import os
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import forebay

N = 12


@pytest.fixture
def ds(tmp_path: Path) -> forebay.Dataset:
    paths = []
    for i in range(N):
        paths.append(str(tmp_path / f"{i}.npy"))
        np.save(paths[-1], np.full((4, 3), i, np.float32))
    return forebay.index.table(
        str(tmp_path / "ds"), {"x": paths}, file_columns={"x": forebay.index.File()}
    ).dataset


def _pipe(ds: forebay.Dataset, **kw: object) -> forebay.Pipeline:
    plan = forebay.Plan(ds, global_batch_size=4, shuffle=forebay.Shuffle.NONE)
    source = forebay.Tensor("x", dtype=forebay.DType.FLOAT32, shape=(4, 3))
    return forebay.Pipeline(plan, source).to_numpy(**kw)  # type: ignore[arg-type]


@pytest.mark.filterwarnings("ignore:forebay. files modified")
@pytest.mark.parametrize("rows", [3, 9])
def test_a_file_of_another_size_fails_alone(ds: forebay.Dataset, tmp_path: Path, rows: int) -> None:
    np.save(tmp_path / "6.npy", np.zeros((rows, 3), np.float32))
    pipe = _pipe(ds, on_failure=forebay.OnFailure.ZERO)
    steps = pipe.steps()
    assert next(steps)[1]["row"].tolist() == [0, 1, 2, 3]
    b = next(steps)[1]
    assert b["row"].tolist() == [4, 5, 6, 7] and b["valid"].tolist() == [True, True, False, True]
    assert b["x"][:, 0, 0].tolist() == [4, 5, 0, 7]
    (failed,) = pipe.failed_samples()
    assert failed.row == 6 and "6.npy changed since" in failed.reason


def test_a_file_written_again_with_its_size_warns(ds: forebay.Dataset, tmp_path: Path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        next(_pipe(ds).steps())
    os.utime(tmp_path / "0.npy", ns=(1, 1))
    with pytest.warns(match="modified since the dataset was indexed.*0.npy"):
        next(_pipe(ds).steps())


def test_indexing_again_clears_both(ds: forebay.Dataset, tmp_path: Path) -> None:
    for i in range(N):
        np.save(tmp_path / f"{i}.npy", np.full((4, 3), -i, np.float64).astype(np.float32))
    np.save(tmp_path / "0.npy", np.full((4, 3), 7, np.float32))
    paths = [str(tmp_path / f"{i}.npy") for i in range(N)]
    again = forebay.index.table(
        ds.dataset_dir, {"x": paths}, file_columns={"x": forebay.index.File()}
    ).dataset
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert next(_pipe(again).steps())[1]["x"][0, 0, 0] == 7


def test_a_moved_dataset_keeps_its_sizes(tmp_path: Path) -> None:
    d = tmp_path / "a"
    with forebay.writer.Writer(str(d), {"x": forebay.writer.Blob()}) as w:
        w.write({"x": [np.full((4, 3), i, np.float32).tobytes() for i in range(N)]})
    shutil.move(str(d), str(tmp_path / "b"))
    moved = forebay.Dataset(str(tmp_path / "b"))
    assert next(_pipe(moved).steps())[1]["x"][3, 0, 0] == 3
    (part,) = (tmp_path / "b" / "data").iterdir()
    with open(part, "ab") as f:
        f.write(b"more")
    with pytest.raises(forebay.errors.StepFailed, match="changed since"):
        next(_pipe(moved).steps())
