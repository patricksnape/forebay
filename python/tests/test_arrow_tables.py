"""forebay.index.table reads any table with the Arrow stream interface (__arrow_c_stream__): a
pyarrow, pandas or polars table indexes as the same rows given as a dict of lists."""

import math
from typing import Any

import numpy as np
import pytest

import forebay

ROWS: dict[str, list[Any]] = {
    "name": ["a", "b", None],
    "score": [0.5, None, 2.0],
    "count": [1, None, 3],
    "kind": ["x", "y", "x"],
}


def _records(dataset_dir: str, table: Any) -> list[dict[str, Any]]:
    """The manifest's rows (NaN as None, so that rows compare)."""
    ds = forebay.index.table(dataset_dir, table).dataset
    return [
        {k: None if isinstance(v, float) and math.isnan(v) else v for k, v in r.items()} for r in ds
    ]


@pytest.fixture
def expected(tmp_path: Any) -> list[dict[str, Any]]:
    return _records(str(tmp_path / "dict"), ROWS)


def test_a_pyarrow_table_indexes_as_its_rows(tmp_path: Any, expected: Any) -> None:
    pa = pytest.importorskip("pyarrow")
    t = pa.table({**ROWS, "kind": pa.array(ROWS["kind"]).dictionary_encode()})
    assert _records(str(tmp_path / "ds"), t) == expected


def test_a_pandas_dataframe_indexes_as_its_rows(tmp_path: Any, expected: Any) -> None:
    pd = pytest.importorskip("pandas")
    # pandas exports its Arrow stream through pyarrow.
    pytest.importorskip("pyarrow")
    df = pd.DataFrame(
        {
            "name": pd.array(ROWS["name"], dtype="string"),
            "score": [0.5, float("nan"), 2.0],
            "count": pd.array(ROWS["count"], dtype="Int64"),
            "kind": pd.Categorical(ROWS["kind"]),
        },
        # An index is not a column of the table.
        index=[10, 20, 30],
    )
    assert _records(str(tmp_path / "ds"), df) == expected


def test_a_polars_dataframe_indexes_as_its_rows(tmp_path: Any, expected: Any) -> None:
    pl = pytest.importorskip("polars")
    df = pl.DataFrame({k: v for k, v in ROWS.items() if k != "kind"}).with_columns(
        pl.Series("kind", ROWS["kind"], dtype=pl.Categorical)
    )
    assert _records(str(tmp_path / "ds"), df) == expected


def test_a_column_of_an_unsupported_type_is_named(tmp_path: Any) -> None:
    pa = pytest.importorskip("pyarrow")
    t = pa.table({"when": pa.array([0, 1], pa.timestamp("ns"))})
    with pytest.raises(ValueError, match="column when: type .* is not supported"):
        forebay.index.table(str(tmp_path / "ds"), t)


def test_an_object_that_is_not_a_table_is_refused(tmp_path: Any) -> None:
    with pytest.raises(TypeError, match="__arrow_c_stream__"):
        forebay.index.table(str(tmp_path / "ds"), 42)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "boxes",
    [
        [[[0, 1, 2, 3]], [[4, 5, 6, 7], [8, 9, 10, 11]]],
        [np.zeros((1, 4), np.float32), np.zeros((0, 4), np.float32)],
        [[[0, 1, 2, 3], [4]], [[5]]],
        np.zeros((2, 3, 4), np.float32),
    ],
    ids=["lists", "arrays", "uneven", "3-D"],
)
def test_nested_lists_are_refused(tmp_path: Any, boxes: Any) -> None:
    with pytest.raises(ValueError, match=r"column boxes: .*forebay\.writer\.Tensor"):
        forebay.index.table(str(tmp_path / "ds"), {"label": [0, 1], "boxes": boxes})


def test_a_matrix_is_a_list_per_row(tmp_path: Any) -> None:
    root = str(tmp_path / "ds")
    forebay.index.table(root, {"box": np.arange(8, dtype=np.float32).reshape(2, 4)})
    ds = forebay.Dataset(root)
    assert [r["box"] for r in ds] == [[0, 1, 2, 3], [4, 5, 6, 7]] and ds[1]["box"] == [4, 5, 6, 7]
