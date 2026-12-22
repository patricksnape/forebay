"""Class names in a given order: a split without every class keeps the codes of the others."""

from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay import writer

NAMES = ["fox", "cat", "dog"]


def _codes(ds: forebay.Dataset) -> list[int]:
    plan = forebay.Plan(ds, global_batch_size=3, shuffle=forebay.Shuffle.NONE)
    pipe = forebay.Pipeline(plan, forebay.Fields("species")).to_numpy()
    return np.asarray(next(iter(pipe))[1]["species"]).tolist()


def _indexed(d: Path, values: list[str | None], classes: list[str] | None) -> forebay.Dataset:
    given = {} if classes is None else {"classes": {"species": classes}}
    return forebay.index.table(str(d), {"species": values}, **given).dataset  # type: ignore[arg-type]


def test_a_split_without_a_class_keeps_the_codes(tmp_path: Path) -> None:
    train = _indexed(tmp_path / "train", ["dog", "fox", "cat"] * 2, None)
    names = forebay.attributes(train).names["species"]
    val = _indexed(tmp_path / "val", ["fox", None, "cat"], names)
    assert _codes(train) == [1, 2, 0] and _codes(val) == [2, -1, 0]
    assert forebay.attributes(val).names["species"] == names


def test_the_given_order_reaches_written_and_joined_datasets(tmp_path: Path) -> None:
    with writer.Writer(str(tmp_path / "w"), {"species": writer.Category(classes=NAMES)}) as w:
        w.write({"species": ["dog", "fox", "fox"]})
    a = forebay.Dataset(str(tmp_path / "w"))
    assert _codes(a) == [2, 0, 0]
    b = _indexed(tmp_path / "b", ["owl", "cat", "ant"], None)
    from forebay.tools.union import union

    union(str(tmp_path / "u"), [a, b], names=["a", "b"])
    both = forebay.attributes(forebay.Dataset(str(tmp_path / "u")))
    assert both.names["species"] == [*NAMES, "ant", "owl"]
    assert both["species"].tolist() == [2, 0, 0, 4, 1, 3]


def test_priming_keeps_the_given_order(tmp_path: Path) -> None:
    schema = {"x": writer.Blob(), "species": writer.Category(classes=NAMES)}
    with writer.Writer(str(tmp_path / "w"), schema) as w:
        w.write({"x": [b"0", b"1", b"2"], "species": ["dog", "cat", "dog"]})
    forebay.prime(forebay.Dataset(str(tmp_path / "w")), str(tmp_path / "p"))
    assert forebay.attributes(forebay.Dataset(str(tmp_path / "p"))).names["species"] == NAMES


@pytest.mark.parametrize(
    ("values", "classes", "message"),
    [
        (["cat", "owl"], ["cat", "dog"], "'owl'.*not in its classes"),
        (["cat", "dog"], ["cat", "dog", "cat"], "listed twice"),
        ([0, 1], ["cat", "dog"], "holds numbers"),
    ],
)
def test_names_outside_the_classes_raise(
    tmp_path: Path, values: list, classes: list[str], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _indexed(tmp_path / "ds", values, classes)
    with pytest.raises(ValueError, match="no column 'kind'"):
        forebay.index.table(str(tmp_path / "e"), {"species": ["a"]}, classes={"kind": ["a"]})
