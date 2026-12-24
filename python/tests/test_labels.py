"""Labels are delivered by `forebay.Fields`, in their stored type, with `missing=` where null."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay import writer
from forebay.keys import is_null_of

GPU = os.environ.get("FOREBAY_GPU_TESTS") == "1"
DEVICES = ["cpu", *(["cuda:0"] if GPU else [])]


def _dataset(d: Path, **columns: tuple[Any, list[Any]]) -> forebay.Dataset:
    """Eight images and columns of `(type, values)`."""
    images = []
    for i in range(8):
        b = io.BytesIO()
        Image.fromarray(np.full((16, 16, 3), 20 * i, np.uint8)).save(b, "PNG")
        images.append(b.getvalue())
    schema = {"image": writer.Blob(), **{c: t for c, (t, _) in columns.items()}}
    with writer.Writer(str(d / "ds"), schema) as w:
        w.write({"image": images, **{c: v for c, (_, v) in columns.items()}})
    return forebay.Dataset(str(d / "ds"))


def _pipe(ds: forebay.Dataset, *fields: forebay.Fields) -> forebay.Pipeline:
    plan = forebay.Plan(ds, global_batch_size=8, seed=0, shuffle=forebay.Shuffle.NONE)
    return forebay.Pipeline(plan, forebay.Image(), *fields).transform(forebay.Resize((8, 8)))


def _batch(pipe: forebay.Pipeline, device: str = "cpu") -> forebay.Batch:
    pipe = pipe.to_numpy() if device == "cpu" else pipe.to_torch(device)
    return next(pipe.steps())[1]


def _host(x: Any) -> Any:
    return x if isinstance(x, np.ndarray) else x.cpu().numpy()


INTS = (np.int32, [3, 1, None, 0, 2, None, 1, 3])


def test_a_label_is_delivered_only_when_read(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, label=(np.int64, list(range(8))))
    assert "label" not in _batch(_pipe(ds))
    assert _batch(_pipe(ds, forebay.Fields("label")))["label"].tolist() == list(range(8))


@pytest.mark.parametrize("device", DEVICES)
def test_a_label_keeps_its_stored_type(tmp_path: Path, device: str) -> None:
    ds = _dataset(tmp_path, label=(np.float32, [0.5, 1.5, None, 3, 4, 5, 6, 7]))
    got = _host(_batch(_pipe(ds, forebay.Fields("label")), device)["label"])
    assert got.dtype == np.float32 and np.isnan(got[2])
    assert np.delete(got, 2).tolist() == [0.5, 1.5, 3, 4, 5, 6, 7]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("missing", [-1, -100])
def test_a_missing_class_is_the_value_asked_for(tmp_path: Path, device: str, missing: int) -> None:
    ds = _dataset(tmp_path, label=INTS)
    b = _batch(_pipe(ds, forebay.Fields("label", missing=missing)), device)
    got = _host(b["label"])
    assert got.dtype == np.int32
    assert got.tolist() == [3, 1, missing, 0, 2, missing, 1, 3]
    assert np.flatnonzero(_host(b[is_null_of("label")])).tolist() == [2, 5]


def test_a_missing_string_category_and_bool(tmp_path: Path) -> None:
    ds = _dataset(
        tmp_path,
        label=(str, ["b", "a", None, "a", "b", "a", "a", "b"]),
        flag=(bool, [True, None, True, False, True, True, None, True]),
    )
    b = _batch(_pipe(ds, forebay.Fields("label", missing=-100), forebay.Fields("flag")))
    assert b["label"].tolist() == [1, 0, -100, 0, 1, 0, 0, 1]
    assert b["flag"].tolist() == [True, False, True, False, True, True, False, True]


def test_a_type_that_cannot_hold_missing_raises(tmp_path: Path) -> None:
    ds = _dataset(
        tmp_path,
        label=(np.uint8, [3, 1, None, 0, 2, 0, 1, 3]),
        whole=(np.uint8, list(range(8))),
    )
    with pytest.raises(ValueError, match=r"Fields\('label'\): 1 values are missing.*uint8"):
        _batch(_pipe(ds, forebay.Fields("label")))
    b = _batch(_pipe(ds, forebay.Fields("label", missing=255), forebay.Fields("whole")))
    assert b["label"].dtype == np.uint8 and b["label"][2] == 255
    assert b["whole"].tolist() == list(range(8))


def test_missing_is_an_integer() -> None:
    with pytest.raises(TypeError, match="missing="):
        forebay.Fields("label", missing=0.5)  # type: ignore[arg-type]


def test_mixup_says_which_field_it_needs(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, label=(np.int64, list(range(8))))
    pipe = _pipe(ds).mixup(forebay.Mixup(num_classes=8, mixup_alpha=0.8))
    with pytest.raises(ValueError, match=r"forebay\.Fields\('label'\)"):
        _batch(pipe)


def test_a_folder_of_videos_has_its_subdirectories_as_labels(tmp_path: Path) -> None:
    for name in ("cat/a.mp4", "cat/b.mp4", "dog/a.mp4", "loose.mp4"):
        p = tmp_path / "videos" / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
    folder = forebay.Dataset(str(tmp_path / "videos"), kind=forebay.SourceKind.FOLDER)
    a = forebay.attributes(folder)
    assert a["label"].tolist() == [0, 0, 1, -1]
    assert a.names["label"] == ["cat", "dog"]
