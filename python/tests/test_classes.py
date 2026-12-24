"""Class names in a given order: a split without every class keeps the codes of the others."""

from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay import writer
from forebay.index import union

NAMES = ["fox", "cat", "dog"]


def _codes(ds: forebay.Dataset) -> list[int]:
    plan = forebay.Plan(ds, global_batch_size=3, shuffle=forebay.Shuffle.NONE)
    pipe = forebay.Pipeline(plan, forebay.Fields("species")).to_numpy()
    return np.asarray(next(pipe.steps())[1]["species"]).tolist()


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


def _labeled(d: Path, rows: dict[str, list]) -> forebay.Dataset:
    return forebay.index.table(str(d), rows).dataset


def _labels(ds: forebay.Dataset) -> list[tuple[object, object]]:
    return [(ds[i].get("label"), ds[i].get("class")) for i in range(len(ds))]


def test_a_union_numbers_labels_by_the_joined_names(tmp_path: Path) -> None:
    a = _labeled(tmp_path / "a", {"label": [1, 0, 1], "class": ["y", "x", "y"]})
    b = _labeled(tmp_path / "b", {"label": [0, 1, -1], "class": ["y", "z", None]})
    both = union(tmp_path / "u", [a, b], names=["a", "b"]).dataset
    assert both.classes == ["x", "y", "z"]
    assert _labels(both) == [(1, "y"), (0, "x"), (1, "y"), (1, "y"), (2, "z"), (-1, None)]
    # A union is a dataset like any other.
    again = union(tmp_path / "v", [b, both], names=["b", "u"]).dataset
    assert again.classes == ["y", "z", "x"]
    assert [x for x, _ in _labels(again)] == [0, 1, -1, 0, 2, 0, 0, 1, -1]


def test_a_union_keeps_classes_without_samples(tmp_path: Path) -> None:
    for c in ("ant", "bee", "cow"):
        (tmp_path / "i" / c).mkdir(parents=True)
    (tmp_path / "i" / "cow" / "0.bin").write_bytes(b"x")
    with pytest.warns(UserWarning, match="no samples in 2 class folders"):
        a = forebay.index.files(
            tmp_path / "a", tmp_path / "i" / "*" / "*", fields_from_path=forebay.index.IMAGE_FOLDER
        ).dataset
    b = _labeled(tmp_path / "b", {"label": [0], "class": ["dog"]})
    both = union(tmp_path / "u", [a, b], names=["a", "b"]).dataset
    assert both.classes == ["ant", "bee", "cow", "dog"]
    assert _labels(both) == [(2, "cow"), (3, "dog")]


def test_a_union_of_numbers_keeps_them_and_refuses_a_mix(tmp_path: Path) -> None:
    a = _labeled(tmp_path / "a", {"label": [1, 0]})
    b = _labeled(tmp_path / "b", {"label": [1, 5]})
    named = _labeled(tmp_path / "n", {"label": [0, 1], "class": ["x", "y"]})
    none = _labeled(tmp_path / "o", {"other": [0]})
    both = union(tmp_path / "u", [a, b], names=["a", "b"]).dataset
    assert [x for x, _ in _labels(both)] == [1, 0, 1, 5]
    with pytest.raises(ValueError, match=r"labels of 'n' have class names and those of 'b' have"):
        union(tmp_path / "v", [named, b], names=["n", "b"])
    union(tmp_path / "w", [named, none], names=["n", "o"])
    text = _labeled(tmp_path / "t", {"label": ["x", "x"]})
    with pytest.raises(ValueError, match="'label' holds text in 't' and numbers in 'a'"):
        union(tmp_path / "x", [a, text], names=["a", "t"])


def test_classes_says_why_free_text_has_none(tmp_path: Path) -> None:
    ds = _labeled(tmp_path / "a", {"label": [f"name {i}" for i in range(2000)]})
    with pytest.raises(ValueError, match="its labels are free text"):
        _ = ds.classes
