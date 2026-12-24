"""A mask read as an image column holds its files' stored values, in one channel."""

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
N, S = 4, 32


def _classes(i: int, values: list[int], dtype: type) -> Any:
    """Row `i`'s classes: 8-pixel squares of `values`."""
    y, x = np.mgrid[:S, :S]
    return np.asarray(values, dtype)[(x // 8 + y // 8 + i) % len(values)]


def _save(kind: str, a: Any, path: Path) -> None:
    if kind == "palette":
        im = Image.fromarray(a, "P")
        im.putpalette([(i * 37 + c * 11) % 256 for i in range(256) for c in range(3)])
    elif kind == "bits":
        im = Image.fromarray(a.astype(bool))
    elif kind == "colour":
        im = Image.fromarray(np.stack([a, a * 2, a * 3], -1).astype(np.uint8))
    else:
        im = Image.fromarray(a)
    im.save(path)


KINDS = {
    "palette": ([0, 1, 20, 255], np.uint8),
    "grey": ([0, 1, 20, 255], np.uint8),
    "bits": ([0, 1], np.uint8),
    "sixteen": ([0, 100, 2000, 65535], np.uint16),
}


def _dataset(d: Path, kind: str, suffix: str = "png") -> tuple[forebay.Dataset, list[Any]]:
    values, dtype = KINDS.get(kind, ([1, 2, 3], np.uint8))
    rows: dict[str, list[str]] = {"image": [], "mask": []}
    want = []
    for i in range(N):
        want.append(_classes(i, values, dtype))
        # The photo's red channel is the mask's square number, to compare geometry with.
        photo = np.zeros((S, S, 3), np.uint8)
        Image.fromarray(photo + 9 * i).save(d / f"{i}.png")
        _save(kind, want[-1], d / f"{i}-mask.{suffix}")
        rows["image"].append(str(d / f"{i}.png"))
        rows["mask"].append(str(d / f"{i}-mask.{suffix}"))
    forebay.index.table(str(d / "ds"), rows, file_columns={c: forebay.index.File() for c in rows})
    return forebay.Dataset(str(d / "ds")), want


def _batch(ds: forebay.Dataset, device: str, *ops: Any, **mask: Any) -> forebay.Batch:
    plan = forebay.Plan(ds, global_batch_size=N, seed=3, shuffle=forebay.Shuffle.NONE)
    pipe = forebay.Pipeline(
        plan,
        forebay.Image(),
        forebay.Image("mask", role=forebay.Role.MASK, belongs_to="image", **mask),
    )
    if ops:
        pipe = pipe.transform(*ops)
    pipe = (
        pipe.to_numpy(max_failures=0) if device == "cpu" else pipe.to_torch(device, max_failures=0)
    )
    b = next(pipe.steps())[1]
    return {k: v.cpu().numpy() if hasattr(v, "cpu") else v for k, v in b.items()}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", KINDS)
def test_a_mask_holds_its_stored_values(tmp_path: Path, kind: str, device: str) -> None:
    ds, want = _dataset(tmp_path, kind)
    got = _batch(ds, device)["mask"]
    assert got.shape == (N, 1, S, S) and got.dtype == want[0].dtype
    np.testing.assert_array_equal(got[:, 0], np.stack(want))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ["palette", "sixteen"])
def test_a_cropped_mask_keeps_only_stored_values(tmp_path: Path, kind: str, device: str) -> None:
    ds, _ = _dataset(tmp_path, kind)
    b = _batch(ds, device, forebay.RandomResizedCrop(24, scale=(0.3, 1.0)), forebay.HFlip())
    assert b["image"].shape == (N, 3, 24, 24) and b["mask"].shape == (N, 1, 24, 24)
    assert set(np.unique(b["mask"])) <= set(KINDS[kind][0])


@pytest.mark.parametrize("device", DEVICES)
def test_the_image_is_normalised_and_its_mask_is_not(tmp_path: Path, device: str) -> None:
    ds, want = _dataset(tmp_path, "palette")
    b = _batch(ds, device, forebay.Resize((S, S)), forebay.Normalize())
    assert b["image"].dtype == np.float32
    np.testing.assert_array_equal(b["mask"][:, 0], np.stack(want))


def test_a_mask_of_colours_raises_and_reads_as_rgb_when_asked(tmp_path: Path) -> None:
    ds, want = _dataset(tmp_path, "colour")
    with pytest.raises(ValueError, match=r"3 colour channels.*pixels=forebay\.Pixels\(\)"):
        _batch(ds, "cpu")
    got = _batch(ds, "cpu", pixels=forebay.Pixels())["mask"]
    assert got.shape == (N, 3, S, S)
    np.testing.assert_array_equal(got[:, 2], np.stack(want) * 3)


def test_a_later_mask_of_more_bits_fails_with_the_reason(tmp_path: Path) -> None:
    ds, _ = _dataset(tmp_path, "grey")
    Image.fromarray(_classes(2, [0, 700], np.uint16)).save(tmp_path / "2-mask.png")
    forebay.index.table(
        str(tmp_path / "again"),
        {
            c: [str(tmp_path / f"{i}{e}.png") for i in range(N)]
            for c, e in (("image", ""), ("mask", "-mask"))
        },
        file_columns={c: forebay.index.File() for c in ("image", "mask")},
    )
    with pytest.raises(forebay.errors.TooManyFailures, match="16-bit values"):
        _batch(forebay.Dataset(str(tmp_path / "again")), "cpu")


def test_priming_keeps_a_palette_masks_indices(tmp_path: Path) -> None:
    ds, want = _dataset(tmp_path, "palette")
    forebay.prime(
        ds,
        str(tmp_path / "primed"),
        transcode={"image": forebay.writer.Image(forebay.Codec.PNG, short_side=S // 2)},
        sources=(
            forebay.Image(),
            forebay.Image("mask", role=forebay.Role.MASK, belongs_to="image"),
        ),
    )
    b = _batch(forebay.Dataset(str(tmp_path / "primed")), "cpu")
    assert b["mask"].shape == (N, 1, S // 2, S // 2)
    # Nearest neighbour at half the size: the pixel right and below each output pixel's centre.
    np.testing.assert_array_equal(b["mask"][:, 0], np.stack(want)[b["row"]][:, 1::2, 1::2])
