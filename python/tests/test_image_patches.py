"""Patches of images (`Plan(units=forebay.Patches(...))` over `forebay.Image`), against slices."""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay

GPU = os.environ.get("FOREBAY_GPU_TESTS") == "1"
DEVICES = ["cpu", *(["cuda:0"] if GPU else [])]
SIZES = [(40, 56), (64, 48), (33, 70), (50, 50), (90, 41), (37, 37)]
H, W = 32, 24
GREY = forebay.Pixels(channels=1)


def _dataset(d: Path, suffix: str = "png") -> tuple[forebay.Dataset, dict[str, list[Any]]]:
    """Images, one-channel images and 16-bit masks of several sizes, and what they decode to."""
    rng = np.random.default_rng(0)
    want: dict[str, list[Any]] = {"image": [], "grey": [], "mask": []}
    files: dict[str, list[str]] = {c: [] for c in want}
    for i, (h, w) in enumerate(SIZES):
        y, x = np.mgrid[:h, :w]
        smooth = np.stack([x * 3, y * 2, x + y], -1).astype(np.uint8)
        for c, a in {
            "image": smooth if suffix == "jpg" else rng.integers(0, 256, (h, w, 3), np.uint8),
            "grey": smooth[..., 0] if suffix == "jpg" else rng.integers(0, 256, (h, w), np.uint8),
            "mask": rng.integers(0, 2000, (h, w), np.uint16),
        }.items():
            path = d / f"{i}-{c}.{'png' if c == 'mask' else suffix}"
            Image.fromarray(a).save(path)
            want[c].append(np.asarray(Image.open(path)))
            files[c].append(str(path))
    table = {
        **files,
        "width": [w for _, w in SIZES],
        "height": [h for h, _ in SIZES],
        "number": list(range(len(SIZES))),
        "points": np.tile(np.array([[10, 12], [0, 0]], np.float32), (len(SIZES), 1, 1)),
    }
    forebay.index.table(str(d / "ds"), table, file_columns={c: forebay.index.File() for c in files})
    return forebay.Dataset(str(d / "ds")), want


def _pipe(ds: forebay.Dataset, units: forebay.Patches, *sources: Any, **plan: Any) -> Any:
    plan = {"global_batch_size": 4, "seed": 5, **plan}
    return forebay.Pipeline(forebay.Plan(ds, units=units, **plan), *sources)


def _batches(pipe: Any, device: str, steps: int = 9) -> list[dict[str, Any]]:
    out = (
        pipe.to_numpy(max_failures=0) if device == "cpu" else pipe.to_torch(device, max_failures=0)
    )
    got = []
    for _, b in zip(range(steps), out.steps()):
        batch = {k: v.cpu().numpy() if hasattr(v, "cpu") else v for k, v in b[1].items()}
        got.append({k: np.array(v) for k, v in batch.items() if isinstance(v, np.ndarray)})
    return got


def _planes(a: Any) -> Any:
    return a[None] if a.ndim == 2 else a.transpose(2, 0, 1)


@pytest.mark.parametrize("device", DEVICES)
def test_random_patches_are_slices_of_the_image_its_mask_and_its_grey_image(
    tmp_path: Path, device: str
) -> None:
    ds, want = _dataset(tmp_path)
    pipe = _pipe(
        ds,
        forebay.Patches((H, W), per_row=3),
        forebay.Image(),
        forebay.Image("mask", role=forebay.Role.MASK, belongs_to="image"),
        forebay.Image("grey", pixels=GREY),
        forebay.Fields("number"),
    )
    places = set()
    for b in _batches(pipe, device):
        assert b["image"].shape == (4, 3, H, W) and b["image"].dtype == np.uint8
        assert b["mask"].shape == (4, 1, H, W) and b["mask"].dtype == np.uint16
        assert b["grey"].shape == (4, 1, H, W) and b["grey"].dtype == np.uint8
        for k, row in enumerate(b["number"]):
            x, y, w, h = b["crop"][k]
            assert (w, h) == (W, H) and x == int(x) and y == int(y)
            at = np.s_[:, int(y) : int(y) + H, int(x) : int(x) + W]
            for c in want:
                np.testing.assert_array_equal(b[c][k], _planes(want[c][row])[at], err_msg=c)
            places.add((int(row), int(x), int(y)))
    assert len(places) > 24


def test_each_row_gives_per_row_patches_an_epoch_and_the_plan_says_so(tmp_path: Path) -> None:
    ds, _ = _dataset(tmp_path)
    units = forebay.Patches((H, W), per_row=2)
    plan = forebay.Plan(ds, global_batch_size=4, seed=5, units=units)
    assert plan.samples(epoch=0) == 12 and plan.steps(epoch=0) == 3
    numbers = np.concatenate(
        [
            b["number"]
            for b in _batches(_pipe(ds, units, forebay.Image(), forebay.Fields("number")), "cpu", 3)
        ]
    )
    assert Counter(numbers.tolist()) == dict.fromkeys(range(6), 2)


@pytest.mark.parametrize("stride", [None, (20, 10)])
@pytest.mark.parametrize("device", DEVICES)
def test_a_grid_gives_every_patch_once(tmp_path: Path, device: str, stride: Any) -> None:
    ds, want = _dataset(tmp_path)
    dy, dx = stride or (H, W)
    expect = {
        (i, x, y)
        for i, (h, w) in enumerate(SIZES)
        for y in range(0, h - H + 1, dy)
        for x in range(0, w - W + 1, dx)
    }
    pipe = _pipe(
        ds,
        forebay.Patches((H, W), at=forebay.Grid(stride=stride)),
        forebay.Image(),
        forebay.Image("mask", role=forebay.Role.MASK, belongs_to="image"),
        forebay.Fields("number"),
        global_batch_size=1,
    )
    assert pipe.plan.samples(epoch=0) == len(expect)
    seen = Counter()
    for b in _batches(pipe, device, len(expect)):
        row, (x, y, _, _) = int(b["number"][0]), b["crop"][0].astype(int)
        for c in ("image", "mask"):
            np.testing.assert_array_equal(
                b[c][0], _planes(want[c][row])[:, y : y + H, x : x + W], err_msg=c
            )
        seen[(row, int(x), int(y))] += 1
    assert seen == dict.fromkeys(expect, 1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("column", ["image", "grey"])
def test_a_jpegs_patch_is_the_whole_images(tmp_path: Path, column: str, device: str) -> None:
    ds, want = _dataset(tmp_path, "jpg")
    image = forebay.Image(column, pixels=GREY if column == "grey" else forebay.Pixels())
    for b in _batches(
        _pipe(ds, forebay.Patches((H, W)), image, forebay.Fields("number")), device, 6
    ):
        for k, row in enumerate(b["number"]):
            x, y = b["crop"][k][:2].astype(int)
            whole = _planes(want[column][row])[:, y : y + H, x : x + W].astype(int)
            # (chroma at the edge of the decoded part)
            assert np.abs(b[column][k].astype(int) - whole).max() <= 4


@pytest.mark.parametrize("device", DEVICES)
def test_a_flip_moves_the_image_and_its_mask(tmp_path: Path, device: str) -> None:
    ds, want = _dataset(tmp_path)
    pipe = _pipe(
        ds,
        forebay.Patches((H, W)),
        forebay.Image(),
        forebay.Image("mask", role=forebay.Role.MASK, belongs_to="image"),
        forebay.Fields("number"),
    ).transform(forebay.HFlip(p=1.0))
    for b in _batches(pipe, device, 3):
        for k, row in enumerate(b["number"]):
            x, y = b["crop"][k][:2].astype(int)
            for c in ("image", "mask"):
                a = _planes(want[c][row])[:, y : y + H, x : x + W]
                np.testing.assert_array_equal(b[c][k], a[..., ::-1], err_msg=c)


@pytest.mark.parametrize("window", [None, forebay.StorageWindow(reuse=4)])
@pytest.mark.parametrize("device", DEVICES)
def test_points_and_boxes_follow_the_patch(tmp_path: Path, device: str, window: Any) -> None:
    ds, want = _dataset(tmp_path)
    for at in (forebay.Anywhere(), forebay.Grid(stride=16)):
        pipe = _pipe(
            ds,
            forebay.Patches((H, W), per_row=1, at=at),
            forebay.Image(),
            forebay.Tensor("points", role=forebay.Role.POINTS, belongs_to="image", pad=2),
            forebay.Fields("number"),
            shuffle=window or forebay.Shuffle.GLOBAL,
        )
        for b in _batches(pipe, device, 4):
            for k, row in enumerate(b["number"]):
                x, y = b["crop"][k][:2]
                np.testing.assert_allclose(b["points"][k], [[10 - x, 12 - y], [0 - x, 0 - y]])
                at_ = np.s_[:, int(y) : int(y) + H, int(x) : int(x) + W]
                np.testing.assert_array_equal(b["image"][k], _planes(want["image"][row])[at_])


@pytest.mark.parametrize("window", [None, forebay.StorageWindow(reuse=2)])
def test_ranks_share_a_grid(tmp_path: Path, window: Any) -> None:
    ds, _ = _dataset(tmp_path)
    units = forebay.Patches((H, W), at=forebay.Grid(stride=8))
    seen: Counter[Any] = Counter()
    n = 0
    for rank in range(2):
        plan = forebay.Plan(
            ds,
            global_batch_size=2,
            units=units,
            world_size=2,
            rank=rank,
            shuffle=window or forebay.Shuffle.GLOBAL,
            last=forebay.Last.DROP,
        )
        n = plan.samples(epoch=0)
        pipe = forebay.Pipeline(plan, forebay.Image(), forebay.Fields("number"))
        for _, b in pipe.to_numpy().epoch(0):
            for r, c in zip(b["number"], np.asarray(b["crop"])):
                seen[(int(r), int(c[0]), int(c[1]))] += 1
    assert set(seen.values()) == {1} and len(seen) >= n - 1


def test_the_preview_reads_what_the_loop_does_and_priming_keeps_the_size(tmp_path: Path) -> None:
    from forebay.priming import plan_prime

    ds, _ = _dataset(tmp_path)
    for units in (
        forebay.Patches((H, W), per_row=3),
        forebay.Patches((H, W), at=forebay.Grid(stride=16)),
    ):
        pipe = _pipe(ds, units, forebay.Image(), forebay.Fields("number"))
        planned = pipe.view(steps=5).samples["row"].reshape(5, 4)
        got = np.stack([b["row"] for b in _batches(pipe, "cpu", 5)])
        np.testing.assert_array_equal(planned, got)
        spec = plan_prime(pipe)[0]["image"]
        assert spec.short_side is None and spec.geometry is None
        assert any("re-read their image" in i.title for i in pipe.check(steps=5))


def test_patches_need_images_at_least_their_size(tmp_path: Path) -> None:
    ds, _ = _dataset(tmp_path)
    units = forebay.Patches((H, 45))
    with pytest.raises(ValueError, match=r"2 images are smaller .*where='width >= 45 and height"):
        _pipe(ds, units, forebay.Image())
    pipe = _pipe(
        ds, units, forebay.Image(), forebay.Fields("number"), where="width >= 45 and height >= 32"
    )
    numbers = {int(i) for b in _batches(pipe, "cpu", 4) for i in b["number"]}
    assert numbers == {0, 1, 2, 3}


def test_what_patches_of_images_do_not_take(tmp_path: Path) -> None:
    ds, _ = _dataset(tmp_path)
    with pytest.raises(ValueError, match="centres patches of volumes"):
        _pipe(ds, forebay.Patches((H, W), at=forebay.Foreground("mask")), forebay.Image())
    with pytest.raises(ValueError, match="an image takes 2 sizes"):
        _pipe(ds, forebay.Patches((8, 8, 8)), forebay.Image())
    with pytest.raises(ValueError, match="sized already"):
        _pipe(ds, forebay.Patches((H, W)), forebay.Image()).transform(forebay.Resize((8, 8)))
    grid = forebay.Patches((H, W), at=forebay.Grid())
    with pytest.raises(ValueError, match=r"Plan\(epoch_size=\) does not apply"):
        _pipe(ds, grid, forebay.Image(), epoch_size=10)
    with pytest.raises(ValueError, match="several images read column 'image'"):
        _pipe(ds, grid, forebay.Image(name="a"), forebay.Image(name="b"))
    with pytest.raises(ValueError, match="per_row counts random patches"):
        forebay.Patches((H, W), per_row=2, at=forebay.Grid())
    with pytest.raises(ValueError, match=r"at=Grid\(\)"):
        forebay.Patches((H, None))
    files = {"image": [str(tmp_path / "0-image.png")]}
    bare = forebay.index.table(
        str(tmp_path / "bare"), files, file_columns={"image": forebay.index.File()}
    ).dataset
    if "width" not in forebay.Plan(bare).attributes().keys():
        with pytest.raises(ValueError, match="records none"):
            _pipe(bare, forebay.Patches((H, W)), forebay.Image())
