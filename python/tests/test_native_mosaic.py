"""Padded lists and mosaics on the delivery thread: the batches Python would make."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest
from native_path import both
from PIL import Image

import forebay
from forebay.keys import kept_of, length_of

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
    ),
    pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning"),
]

#: The mosaics' side, the most boxes of an image, and a row whose image is truncated.
S, PAD, BAD = 96, 6, 7
SHORT = forebay.ResizeShortestEdge(S, max_size=S), forebay.Pad(multiple_of=S)
NORM = forebay.Normalize((0.5, 0.5, 0.5), (0.25, 0.25, 0.25))


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Images of several shapes with 0 to PAD boxes, their classes and an area each."""
    root = tmp_path_factory.mktemp("mosaic")
    rng = np.random.default_rng(0)
    table: dict[str, list[Any]] = {c: [] for c in ("image", "boxes", "cls", "area", "label")}
    for r in range(22):
        w, h = ((128, 128), (160, 96), (100, 150))[r % 3]
        path = root / f"{r}.png"
        Image.fromarray(rng.integers(0, 255, (h, w, 3), np.uint8)).save(path)
        if r == BAD:
            path.write_bytes(path.read_bytes()[:200])
        n = r % (PAD + 1)
        at = rng.random((n, 2)) * (w * 0.6, h * 0.6)
        boxes = np.concatenate([at, at + 20 + rng.random((n, 2)) * 20], 1).astype(np.float32)
        table["image"].append(str(path))
        table["boxes"].append(boxes)
        table["cls"].append(rng.integers(0, 80, n))
        table["area"].append(rng.random(n).astype(np.float32))
        table["label"].append(r % 4)
    files = {"image": forebay.index.File()}
    return forebay.index.table(str(root / "ds"), table, file_columns=files).dataset.dataset_dir


def pipe(dataset_dir: str, *more: Any, zero: bool = False, ops: Any = SHORT, **plan: Any) -> Any:
    plan = {"global_batch_size": 6, "seed": 3, **plan}
    p = forebay.Pipeline(
        forebay.Plan(forebay.Dataset(dataset_dir), **plan),
        forebay.Image(),
        forebay.Tensor("boxes", role=forebay.Role.BOXES, belongs_to="image", pad=PAD),
        forebay.Tensor("cls", belongs_to="boxes", pad=PAD),
        *more,
        forebay.Fields("label"),
    )
    failures = {"on_failure": forebay.OnFailure.ZERO} if zero else {}
    return p.transform(*ops).to_torch("cuda:0", **failures)


AREA = forebay.Tensor("area", belongs_to="boxes", pad=PAD)


@pytest.mark.parametrize("zero", [False, True], ids=["replace", "zero"])
@pytest.mark.parametrize("last", [forebay.Last.WRAP, forebay.Last.PARTIAL])
@pytest.mark.parametrize("more", [(), (AREA,)], ids=["", "companion"])
def test_mosaics(dataset_dir: str, more: Any, last: forebay.Last, zero: bool) -> None:
    p = pipe(dataset_dir, *more, last=last, zero=zero).mosaic(forebay.Mosaic(imgsz=S))
    got = both(p.transform(NORM), stages=3)
    assert sum(b["failures"] for b in got) >= 1
    if last is forebay.Last.PARTIAL:
        assert {len(b["row"]) for b in got} == {6, 4}
    for b in got:
        assert [len(k) for k in b[kept_of("boxes")]] == b[length_of("boxes")].tolist()
    # (a mosaic of four images holds more boxes than one image does)
    assert max(b["boxes"].shape[1] for b in got) > PAD


def test_boxes_follow_an_affine(dataset_dir: str) -> None:
    ops = (*SHORT, forebay.HFlip(), forebay.RandomAffine(20, translate=(0.1, 0.1)), NORM)
    p = pipe(dataset_dir, ops=ops, last=forebay.Last.PARTIAL)
    assert both(p, stages=2)[0]["boxes"].shape == (6, PAD, 4)


def test_a_batch_too_small_for_a_mosaic_raises(dataset_dir: str) -> None:
    p = pipe(dataset_dir, global_batch_size=2).mosaic(forebay.Mosaic(imgsz=S))
    assert p._native_prefix() == 2
    with pytest.raises(ValueError, match="at least 4 images"):
        next(p.steps())


def test_what_the_thread_cannot_do_runs_from_python(dataset_dir: str) -> None:
    # Boxes end to end instead of padded, and images of another size than the mosaic's.
    plan = forebay.Plan(forebay.Dataset(dataset_dir), global_batch_size=6)
    ragged = forebay.Pipeline(plan, forebay.Image(), forebay.Fields("boxes"))
    assert ragged.transform(*SHORT, NORM).to_torch("cuda:0")._native_prefix() == 1
    other = pipe(dataset_dir).mosaic(forebay.Mosaic(imgsz=S * 2))
    assert other._native_prefix() == 1
