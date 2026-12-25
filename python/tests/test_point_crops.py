"""Crops centred on a point (`at=forebay.Point(...)`) or of the output's shape (`ratio=None`)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay

GPU = os.environ.get("FOREBAY_GPU_TESTS") == "1"
DEVICES = ["cpu", *(["cuda:0"] if GPU else [])]
#: (height, width) of each image, and the point its crops are centred on (x, y).
SIZES = [(120, 160), (160, 120), (128, 128), (96, 200), (200, 90), (150, 151)]
POINTS = [(80.0, 60.0), (30.0, 100.0), (64.5, 63.5), (150.0, 40.0), (45.0, 20.0), (-5.0, 400.0)]


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> forebay.Dataset:
    """Images whose red is x and green is y, and depth maps of 16-bit `1000 + 256 y + x`."""
    d = tmp_path_factory.mktemp("points")
    table: dict[str, Any] = {c: [] for c in ("image", "depth", "K", "cx", "cy", "width", "height")}
    for i, ((h, w), (px, py)) in enumerate(zip(SIZES, POINTS)):
        y, x = np.mgrid[:h, :w]
        Image.fromarray(np.stack([x, y, 0 * x], -1).astype(np.uint8)).save(d / f"{i}.png")
        Image.fromarray((1000 + 256 * y + x).astype(np.uint16)).save(d / f"{i}-depth.png")
        np.array([[100, 0, px], [0, 100, py], [0, 0, 1]], np.float32).tofile(d / f"{i}.bin")
        row = (str(d / f"{i}.png"), str(d / f"{i}-depth.png"), str(d / f"{i}.bin"), px, py, w, h)
        for c, v in zip(table, row):
            table[c].append(v)
    file = forebay.index.File()
    files = {c: file for c in ("image", "depth", "K")}
    forebay.index.table(str(d / "ds"), table, file_columns=files)
    return forebay.Dataset(str(d / "ds"))


def batches(ds: Any, device: str, *ops: Any, steps: int = 6, **plan: Any) -> list[dict[str, Any]]:
    pipe = forebay.Pipeline(
        forebay.Plan(ds, **{"global_batch_size": 6, "seed": 4, **plan}),
        forebay.Image(),
        forebay.Image("depth", role=forebay.Role.DEPTH, belongs_to="image"),
        forebay.Tensor(
            "K",
            dtype=forebay.DType.FLOAT32,
            shape=(3, 3),
            role=forebay.Role.INTRINSICS,
            belongs_to="image",
        ),
    ).transform(*ops)
    out = (
        pipe.to_numpy(max_failures=0) if device == "cpu" else pipe.to_torch(device, max_failures=0)
    )
    return [
        {k: np.asarray(v.cpu() if hasattr(v, "cpu") else v) for k, v in b.items()}
        for _, (_, b) in zip(range(steps), out.steps())
    ]


def boxes(b: dict[str, Any], out: tuple[int, int]) -> Any:
    """Each image's crop `[x, y, w, h]`, from what its camera matrix became."""
    fx, fy = b["K"][:, 0, 0] / 100, b["K"][:, 1, 1] / 100
    p = np.array(POINTS)[b["row"]]
    # (a camera matrix counts from the first pixel's centre)
    x = p[:, 0] + 0.5 - (b["K"][:, 0, 2] + 0.5) / fx
    y = p[:, 1] + 0.5 - (b["K"][:, 1, 2] + 0.5) / fy
    return np.stack([x, y, out[1] / fx, out[0] / fy], 1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("out", [(48, 64), (64, 32)])
def test_a_crop_is_centred_on_its_point_in_every_column(
    ds: forebay.Dataset, device: str, out: tuple[int, int]
) -> None:
    crop = forebay.RandomResizedCrop(
        out, scale=(0.3, 1.0), ratio=None, at=forebay.Point("cx", "cy")
    )
    seen = []
    for b in batches(ds, device, crop):
        assert b["image"].shape == (6, 3, *out)
        assert b["depth"].shape == (6, 1, *out) and b["depth"].dtype == np.uint16
        for row, (x, y, w, h), im, depth in zip(b["row"], boxes(b, out), b["image"], b["depth"]):
            H, W = SIZES[row]
            px, py = np.clip(POINTS[row], 0.5, [W - 0.5, H - 0.5])
            assert abs(x + w / 2 - px) < 0.05 and abs(y + h / 2 - py) < 0.05
            assert abs(w / h - out[1] / out[0]) < 1e-2
            assert x > -0.05 and y > -0.05 and x + w < W + 0.05 and y + h < H + 0.05
            # The depth map's pixels are stored values, under the image's.
            v = depth[0].astype(int) - 1000
            u = x + (np.arange(out[1]) + 0.5) * w / out[1]
            t = y + (np.arange(out[0]) + 0.5) * h / out[0]
            assert np.abs(v % 256 + 0.5 - u).max() <= 0.55
            assert np.abs(v // 256 + 0.5 - t[:, None]).max() <= 0.55
            inside = (u > 1) & (u < W - 1)
            assert np.abs(im[0][:, inside] + 0.5 - u[inside]).max(initial=0) < 2
            if (px, py) == POINTS[row] and row in (0, 2):
                seen.append(w * h / (min(W / out[1], H / out[0]) ** 2 * out[0] * out[1]))
    assert min(seen) < 0.5 < 0.8 < max(seen)


@pytest.mark.parametrize("device", DEVICES)
def test_a_crop_of_the_output_shape_anywhere(ds: forebay.Dataset, device: str) -> None:
    out = (48, 64)
    crop = forebay.RandomResizedCrop(out, scale=(0.25, 1.0), ratio=None)
    share, off = [], []
    for b in batches(ds, device, crop):
        for row, (x, y, w, h) in zip(b["row"], boxes(b, out)):
            H, W = SIZES[row]
            assert abs(w / h - out[1] / out[0]) < 1e-2
            assert x > -0.05 and y > -0.05 and x + w < W + 0.05 and y + h < H + 0.05
            share.append(w * h / (min(W / out[1], H / out[0]) ** 2 * out[0] * out[1]))
            off.append(abs(x + w / 2 - W / 2))
    assert 0.24 < min(share) < 0.45 and 0.8 < max(share) < 1.01 and max(off) > 5


@pytest.mark.parametrize("device", DEVICES)
def test_a_flip_moves_the_depth_and_the_camera(ds: forebay.Dataset, device: str) -> None:
    crop = forebay.RandomResizedCrop((48, 64), ratio=None, at=forebay.Point("cx", "cy"))
    plain = batches(ds, device, crop)
    flipped = batches(ds, device, crop, forebay.HFlip(1.0))
    for a, b in zip(plain, flipped):
        assert np.array_equal(a["depth"][..., ::-1], b["depth"])
        assert np.abs(a["image"][..., ::-1].astype(int) - b["image"]).max() <= 1
        assert np.allclose(63 - a["K"][:, 0, 2], b["K"][:, 0, 2], atol=1e-2)


@pytest.mark.skipif(not GPU, reason="needs a GPU")
@pytest.mark.parametrize("ratio", [None, (0.75, 1.5)])
def test_the_cpu_and_the_gpu_crop_alike(ds: forebay.Dataset, ratio: Any) -> None:
    crop = forebay.RandomResizedCrop((40, 40), ratio=ratio, at=forebay.Point("cx", "cy"))
    for a, b in zip(batches(ds, "cpu", crop), batches(ds, "cuda:0", crop)):
        assert np.array_equal(a["depth"], b["depth"]) and np.allclose(a["K"], b["K"], atol=1e-3)
        assert np.abs(a["image"].astype(int) - b["image"]).max() <= 1


@pytest.mark.parametrize("device", DEVICES)
def test_patches_centred_on_a_point(ds: forebay.Dataset, device: str) -> None:
    units = forebay.Patches((32, 40), at=forebay.Point("cx", "cy"))
    pipe = forebay.Pipeline(
        forebay.Plan(ds, global_batch_size=6, seed=4, units=units), forebay.Image()
    )
    _, b = next((pipe.to_numpy() if device == "cpu" else pipe.to_torch(device)).steps())
    for row, im in zip(np.asarray(b["row"]), b["image"]):
        im, (H, W), (px, py) = (
            np.asarray(im.cpu() if device != "cpu" else im),
            SIZES[row],
            POINTS[row],
        )
        x, y = np.clip(px, 0.5, W - 0.5) - 20, np.clip(py, 0.5, H - 0.5) - 16
        x, y = np.clip(x, 0, W - 40), np.clip(y, 0, H - 32)
        assert abs(int(im[0, 0, 0]) - x) <= 0.5 and abs(int(im[1, 0, 0]) - y) <= 0.5
        assert np.array_equal(im[0, 0], np.arange(40) + im[0, 0, 0])


def test_messages(ds: forebay.Dataset) -> None:
    with pytest.raises(ValueError, match="at most 1"):
        forebay.RandomResizedCrop(8, scale=(0.5, 1.2), ratio=None)
    with pytest.raises(TypeError, match="at="):
        forebay.RandomResizedCrop(8, at=("cx", "cy"))  # type: ignore[arg-type]
    crop = forebay.RandomResizedCrop(8, at=forebay.Point("cx", "nope"))
    with pytest.raises((ValueError, KeyError), match="nope"):
        batches(ds, "cpu", crop, steps=1)
