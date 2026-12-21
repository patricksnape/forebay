"""Companions and stages that find their columns by role (`forebay._declare`).

A companion (`Role.NONE` with `belongs_to=` a follower) has one element per element of its follower; the counts are
checked row by row from the manifest, since equal totals can still pair the wrong elements. A mosaic of the image's
`BOXES` follower moves every companion with the boxes through one selection, checked against the mosaic's own
classes (the native composition and the torch reference) on the CPU and the GPU, and exposes where each kept box
came from. Heatmaps read the image's points follower in the coordinates its role says."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import forebay
from forebay import _declare as D
from forebay import writer
from forebay.options import Coords, Role

gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
)


def test_declarations() -> None:
    srcs = [D.image("image"), D.follower("boxes", Role.BOXES, "image"), D.companion("cls", "boxes")]
    assert D.companions(srcs) == {"boxes": ("cls",)}
    assert D.targets(srcs) == {"boxes": Role.BOXES}
    with pytest.raises(ValueError, match="never to another companion"):
        D.by_column([*srcs, D.companion("area", "cls")])
    with pytest.raises(ValueError, match="not declared a follower"):
        D.by_column([*srcs, D.companion("area", "image")])
    with pytest.raises(ValueError, match="an image belongs to nothing"):
        D.Source("image", Role.IMAGE, "boxes")
    with pytest.raises(ValueError, match="cannot follow itself"):
        D.companion("cls", "cls")


def _write(path: str, box_counts: list[int], cls_counts: list[int]) -> forebay.Dataset:
    writer.write(
        path,
        {
            "boxes": writer.Tensor(forebay.DType.FLOAT32, (None, 4)),
            "cls": writer.Tensor(forebay.DType.INT64, (None,)),
            "tags": writer.List(np.int64),
        },
        [
            {
                "boxes": [np.zeros((n, 4), np.float32) for n in box_counts],
                "cls": [np.zeros(n, np.int64) for n in cls_counts],
                "tags": [list(range(n)) for n in box_counts],
            }
        ],
    )
    return forebay.Dataset(path)


def test_alignment_is_checked_per_row(tmp_path: Path) -> None:
    """Boxes of counts (2, 0) and classes of counts (1, 1) have equal totals and are refused at row 0; a list
    column companion is counted by its lists."""
    srcs = [
        D.image("image"),
        D.follower("boxes", Role.BOXES, "image"),
        D.companion("cls", "boxes"),
        D.companion("tags", "boxes"),
    ]
    D.check_aligned(_write(str(tmp_path / "ok"), [2, 0, 3], [2, 0, 3]), srcs)
    with pytest.raises(
        ValueError, match="row 0 has 2 elements of 'boxes' but 1 of its companion 'cls'"
    ):
        D.check_aligned(_write(str(tmp_path / "bad"), [2, 0], [1, 1]), srcs)


def test_heatmaps_by_role() -> None:
    hm = forebay.Heatmaps(sigma=1.0)
    for role, coords in ((Role.POINTS, Coords.CONTINUOUS), (Role.POINTS_INDEX, Coords.INDEX)):
        got = D.heatmaps(hm, [D.image("image"), D.follower("lmk98", role, "image")])
        assert (got.column, got.coords) == ("lmk98", coords)
    with pytest.raises(ValueError, match="found none"):
        D.heatmaps(hm, [D.image("image")])
    with pytest.raises(ValueError, match="found 'a'"):
        D.heatmaps(
            hm,
            [
                D.image("image"),
                D.follower("a", Role.POINTS, "image"),
                D.follower("b", Role.POINTS_INDEX, "image"),
            ],
        )


S = 96


def _batch(device: str, n: int = 8, seed: int = 0) -> dict[str, object]:
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(seed)
    sizes = [(int(rng.integers(S // 2, S + 1)), int(rng.integers(S // 2, S + 1))) for _ in range(n)]
    images = torch.full((n, 3, S, S), 114, dtype=torch.uint8)
    boxes, cls, area = [], [], []
    for i, (h, w) in enumerate(sizes):
        images[i, :, :h, :w] = torch.as_tensor(rng.integers(0, 256, (3, h, w)), dtype=torch.uint8)
        k = int(rng.integers(0, 6))
        x1, y1 = rng.uniform(0, w * 0.7, k), rng.uniform(0, h * 0.7, k)
        b = np.stack(
            [
                x1,
                y1,
                np.minimum(x1 + rng.uniform(4, w * 0.5, k), w),
                np.minimum(y1 + rng.uniform(4, h * 0.5, k), h),
            ],
            1,
        )
        boxes.append(b.astype(np.float32))
        cls.append(rng.integers(0, 80, k).astype(np.int64))
        area.append((rng.uniform(0, 1, k) + 1000 * i).astype(np.float32))
    return {
        "image": images.to(device),
        "image_size": np.asarray(sizes, np.int64),
        "draw": np.arange(n, dtype=np.int64) + 8 * seed,
        "boxes": boxes,
        "cls": cls,
        "area": area,
    }


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
@pytest.mark.parametrize(
    "m", [forebay.Mosaic(imgsz=S), forebay.Mosaic(imgsz=S, p=0.5, degrees=10.0, shear=5.0)]
)
def test_mosaic_by_role_moves_companions(device: str, m: forebay.Mosaic) -> None:
    """The by-role stage's images and boxes equal the plain stage's; its classes equal the classes the mosaic
    itself carries (native, and the torch reference); every companion and the kept sources agree with them."""
    from forebay import mosaic as MO

    srcs = [
        D.image("image"),
        D.follower("boxes", Role.BOXES, "image"),
        D.companion("cls", "boxes"),
        D.companion("area", "boxes"),
    ]
    stage = D.mosaic(m, srcs)
    for seed in range(3):
        b = _batch(device, seed=seed)
        got = stage(b)
        plain = MO.MosaicStage(m, "boxes", "cls")(b)
        assert np.array_equal(np.asarray(got["image"].cpu()), np.asarray(plain["image"].cpu()))
        _, _, ref_cls = MO.apply_reference(
            b["image"],
            b["image_size"],
            b["boxes"],
            b["cls"],
            m,
            b["draw"],
            draws=MO.params(m, b["draw"]),
        )
        for i in range(len(b["boxes"])):
            np.testing.assert_array_equal(
                np.asarray(got["boxes"][i]), np.asarray(plain["boxes"][i])
            )
            np.testing.assert_array_equal(np.asarray(got["cls"][i]), np.asarray(plain["cls"][i]))
            np.testing.assert_array_equal(np.asarray(got["cls"][i]), np.asarray(ref_cls[i].cpu()))
            kept = np.asarray(got[D.kept_of("boxes")][i])
            assert kept.shape == (len(got["boxes"][i]), 2)
            src = [(int(s), int(j)) for s, j in kept]
            np.testing.assert_array_equal(
                np.asarray(got["cls"][i]), [b["cls"][s][j] for s, j in src]
            )
            np.testing.assert_array_equal(
                np.asarray(got["area"][i]), [b["area"][s][j] for s, j in src]
            )


def test_mosaic_by_role_refusals() -> None:
    with pytest.raises(ValueError, match="found none"):
        D.mosaic(forebay.Mosaic(imgsz=S), [D.image("image")])
    with pytest.raises(ValueError, match="no companion"):
        D.mosaic(
            forebay.Mosaic(imgsz=S), [D.image("image"), D.follower("boxes", Role.BOXES, "image")]
        )
