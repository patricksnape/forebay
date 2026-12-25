"""Boxes and points in a list column of the table: arrays of rows that follow their image."""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay
from forebay import writer
from forebay.keys import length_of, offsets_of

S, N = 64, 8


def _rows(d: Path) -> dict[str, Any]:
    """Images with one bright square each; its box, repeated `i % 3 + 1` times, and its corners."""
    from PIL import Image

    rng = np.random.default_rng(0)
    rows: dict[str, Any] = {"image": [], "boxes": [], "points": []}
    for i in range(N):
        y, x = (int(v) for v in rng.integers(4, S - 28, 2))
        img = np.full((S, S, 3), 20, np.uint8)
        img[y : y + 24, x : x + 24] = 235
        Image.fromarray(img).save(d / f"{i}.png")
        rows["image"].append(str(d / f"{i}.png"))
        rows["boxes"].append([[x, y, x + 24, y + 24]] * (i % 3 + 1))
        rows["points"].append(np.array([[x, y], [x + 24, y + 24]], np.float32))
    return rows


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> forebay.Dataset:
    d = tmp_path_factory.mktemp("lists")
    files = {"image": forebay.index.File()}
    return forebay.index.table(str(d / "ds"), _rows(d), file_columns=files).dataset


BOXES = forebay.Tensor("boxes", role=forebay.Role.BOXES, belongs_to="image", pad=4)
POINTS = forebay.Tensor("points", role=forebay.Role.POINTS, belongs_to="image", pad=2)


def test_boxes_in_the_table_follow_crop_and_flip(ds: forebay.Dataset) -> None:
    plan = forebay.Plan(ds, global_batch_size=4, seed=3)
    pipe = forebay.Pipeline(plan, forebay.Image(), BOXES, POINTS).transform(
        forebay.RandomResizedCrop(96, scale=(0.7, 1.0)), forebay.HFlip()
    )
    flips = 0
    for _, b in pipe.to_numpy().epoch(0):
        boxes, points = np.asarray(b["boxes"]), np.asarray(b["points"])
        assert boxes.shape == (4, 4, 4) and boxes.dtype == np.float32
        assert offsets_of("boxes") not in b
        flips += int(np.asarray(b["flip"]).sum())
        for i, row in enumerate(np.asarray(b["row"])):
            n = int(np.asarray(b[length_of("boxes")])[i])
            assert n == row % 3 + 1
            bright = np.argwhere(np.asarray(b["image"])[i, 0] > 128)
            top, left = bright.min(0)
            bottom, right = bright.max(0) + 1
            want = np.clip(boxes[i, 0], 0, 96)
            assert np.abs(want - [left, top, right, bottom]).max() <= 2
            xs = np.sort(points[i, :, 0])
            assert np.allclose(xs, boxes[i, 0, [0, 2]], atol=1e-3)
    assert flips


@pytest.mark.skipif(os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1")
@pytest.mark.parametrize("crop", [True, False], ids=["decoder-crop", "augment"])
def test_the_gpu_moves_lists_as_the_cpu_does(ds: forebay.Dataset, crop: bool) -> None:
    sizing = (forebay.RandomResizedCrop(96), forebay.HFlip()) if crop else ()
    pipe = forebay.Pipeline(
        forebay.Plan(ds, global_batch_size=4, seed=3), forebay.Image(), BOXES, POINTS
    ).transform(*sizing, forebay.RandomAffine(20, translate=(0.1, 0.1)), forebay.Normalize())
    cpu, gpu = pipe.to_numpy(), pipe.to_torch("cuda:0")
    for (_, want), (_, got) in zip(cpu.epoch(0), gpu.epoch(0), strict=True):
        for k in ("boxes", "points"):
            moved = got[k].cpu().numpy()
            np.testing.assert_allclose(moved, np.asarray(want[k]), atol=0.01, err_msg=k)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(
                os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
            ),
        ),
    ],
)
def test_an_unreadable_image_zeroed_keeps_its_boxes(tmp_path: Path, device: str) -> None:
    from PIL import Image

    rows = _rows(tmp_path)
    rows["segments"] = [str(tmp_path / f"{i}-segments.png") for i in range(N)]
    for i, f in enumerate(rows["segments"]):
        Image.fromarray(np.full((S, S), i, np.uint8)).save(f)
    bad = 5
    for c in ("image", "segments"):
        Path(rows[c][bad]).write_bytes(b"?")
    files = {c: forebay.index.File() for c in ("image", "segments")}
    made = forebay.index.table(str(tmp_path / "ds"), rows, file_columns=files).dataset
    p = forebay.Pipeline(
        forebay.Plan(made, global_batch_size=N, seed=3),
        forebay.Image(),
        forebay.Image("segments", role=forebay.Role.MASK, belongs_to="image"),
        BOXES,
    ).transform(forebay.RandomResizedCrop(32))
    zero = forebay.OnFailure.ZERO
    p = p.to_numpy(on_failure=zero) if device == "cpu" else p.to_torch(device, on_failure=zero)
    ((_, b),) = p.epoch(0)
    boxes, valid = (np.asarray(b[k].cpu() if device != "cpu" else b[k]) for k in ("boxes", "valid"))
    for i, row in enumerate(b["row"]):
        assert valid[i] == (row != bad)
        same = np.array_equal(boxes[i, : row % 3 + 1], np.float32(rows["boxes"][row]))
        assert same == (row == bad)


def test_fields_deliver_rows_of_boxes_with_offsets(ds: forebay.Dataset) -> None:
    plan = forebay.Plan(ds, global_batch_size=4, shuffle=forebay.Shuffle.NONE)
    b = next(forebay.Pipeline(plan, forebay.Fields("boxes")).to_numpy().steps())[1]
    assert np.asarray(b["boxes"]).shape == (7, 4)
    assert np.asarray(b[offsets_of("boxes")]).tolist() == [0, 1, 3, 6, 7]


def test_boxes_still_beside_a_crop_warn(ds: forebay.Dataset) -> None:
    plan = forebay.Plan(ds, global_batch_size=4)
    with pytest.warns(UserWarning, match=r"Fields\('boxes'\).*Role.BOXES"):
        next(
            forebay.Pipeline(plan, forebay.Image(), forebay.Fields("boxes"))
            .transform(forebay.RandomResizedCrop(32))
            .to_numpy()
            .steps()
        )
    with pytest.warns(UserWarning, match=r"Tensor\('boxes'\) without a role=.*Role.BOXES"):
        next(
            forebay.Pipeline(plan, forebay.Image(), forebay.Tensor("boxes", pad=4))
            .transform(forebay.RandomResizedCrop(32))
            .to_numpy()
            .steps()
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        next(forebay.Pipeline(plan, forebay.Image(), forebay.Fields("boxes")).to_numpy().steps())
        next(
            forebay.Pipeline(plan, forebay.Image(), BOXES)
            .transform(forebay.RandomResizedCrop(32))
            .to_numpy()
            .steps()
        )


@pytest.mark.parametrize(
    "source",
    [
        forebay.Fields("boxs"),
        forebay.Tensor("boxs"),
        forebay.Image("imge"),
        forebay.Text("captoin", tokenizer=None),
        forebay.Python(lambda s: s, columns=["imge"]),
    ],
    ids=lambda s: type(s).__name__,
)
def test_a_misspelt_column_raises_when_the_pipeline_is_built(
    ds: forebay.Dataset, source: Any
) -> None:
    plan = forebay.Plan(ds, global_batch_size=4)
    with pytest.raises(ValueError, match=r"the dataset has no column '(boxs|imge|captoin)'"):
        forebay.Pipeline(plan, source)
    with pytest.raises(ValueError, match="did you mean 'boxes'"):
        forebay.Pipeline(plan, forebay.Fields("boxs"))


def test_a_function_or_size_of_the_wrong_type_raises_at_once(ds: forebay.Dataset) -> None:
    pipe = forebay.Pipeline(forebay.Plan(ds, global_batch_size=4), forebay.Image())
    with pytest.raises(TypeError, match=r"map\(3\): takes a function"):
        pipe.map(3)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="takes a function of the sample"):
        forebay.Python(3)  # type: ignore[arg-type]
    bad: Any
    for sizing in (forebay.Resize, forebay.CenterCrop, forebay.RandomResizedCrop):
        for bad in ("224", 2.5, (64, "64")):
            with pytest.raises(TypeError, match="a whole number"):
                sizing(bad)
        for bad in (0, (64, 0), (1, 2, 3)):
            with pytest.raises(ValueError, match="size"):
                sizing(bad)


def test_lists_that_do_not_fit_raise(ds: forebay.Dataset, tmp_path: Path) -> None:
    plan = forebay.Plan(ds, global_batch_size=4)
    small = forebay.Tensor("boxes", role=forebay.Role.BOXES, belongs_to="image", pad=2)
    with pytest.raises(ValueError, match=r"pad=2\): row 2 of the dataset has 3 rows"):
        forebay.Pipeline(plan, forebay.Image(), small)
    unpadded = forebay.Tensor("boxes", role=forebay.Role.BOXES, belongs_to="image")
    with pytest.raises(ValueError, match="give pad="):
        forebay.Pipeline(plan, forebay.Image(), unpadded)
    with pytest.raises(ValueError, match="differ in shape"):
        forebay.index.table(str(tmp_path / "x"), {"b": [np.zeros((1, 4)), np.zeros((1, 5))]})


def test_union_and_prime_keep_the_rows_shape(ds: forebay.Dataset, tmp_path: Path) -> None:
    from forebay.index import union

    union(str(tmp_path / "u"), [ds, ds], names=["a", "b"])
    forebay.prime(ds, str(tmp_path / "p"))
    for d, n in (("u", 2 * N), ("p", N)):
        plan = forebay.Plan(forebay.Dataset(str(tmp_path / d)), global_batch_size=n)
        boxes = forebay.Tensor("boxes", pad=3)
        b = next(forebay.Pipeline(plan, boxes).to_numpy().steps())[1]
        assert np.asarray(b["boxes"]).shape == (n, 3, 4)


@pytest.mark.parametrize("on_failure", list(forebay.OnFailure))
def test_a_written_array_longer_than_pad_stops_the_run(
    tmp_path: Path, on_failure: forebay.OnFailure
) -> None:
    schema = {"boxes": writer.Tensor(forebay.DType.FLOAT32, (None, 4))}
    with writer.Writer(str(tmp_path / "w"), schema) as w:
        w.write({"boxes": [np.ones((n, 4), np.float32) for n in (1, 2, 5, 1)]})
    plan = forebay.Plan(forebay.Dataset(str(tmp_path / "w")), global_batch_size=2)
    pipe = forebay.Pipeline(plan, forebay.Tensor("boxes", pad=3)).to_numpy(on_failure=on_failure)
    with pytest.raises(forebay.errors.ReadFailed, match="5 rows, more than pad=3"):
        for _ in pipe.epoch(0):
            pass
