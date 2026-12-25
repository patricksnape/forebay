"""Block masks of image patches: BEiT's rule, the random groups, and the CPU and the GPU alike."""

from __future__ import annotations

import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay.keys import count_of, mask_of
from forebay.masks import BlockMaskStage

GPU = os.environ.get("FOREBAY_GPU_TESTS") == "1"
DEVICES = ["cpu", *(["cuda:0"] if GPU else [])]


def _masks(m: forebay.BlockMasks, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    draws = forebay.random.draw_keys(seed, np.arange(n))
    out = BlockMaskStage(m, [("x", 0)])({"draw": draws, "x": np.zeros((n, 3, 4, 4), np.uint8)})
    return out[mask_of("x")].reshape(n, *m.grid), out[count_of(mask_of("x"))]


def _reference(rng: random.Random, rows: int, cols: int, goal: int) -> np.ndarray:
    """One mask by the rule of the BEiT paper's blockwise masking, with its ten tries per block."""
    mask = np.zeros((rows, cols), bool)
    while (room := goal - int(mask.sum())) > 0:
        for _ in range(10):
            area = rng.uniform(4, room)
            aspect = math.exp(rng.uniform(math.log(0.3), -math.log(0.3)))
            h, w = round(math.sqrt(area * aspect)), round(math.sqrt(area / aspect))
            if h >= rows or w >= cols:
                continue
            top, left = rng.randint(0, rows - h), rng.randint(0, cols - w)
            part = mask[top : top + h, left : left + w]
            if 0 < h * w - part.sum() <= room:
                part[:] = True
                break
        else:
            break
    return mask


def test_masks_cover_the_drawn_share_in_blocks() -> None:
    m = forebay.BlockMasks((14, 10), ratio=(0.2, 0.4), p=1.0)
    masks, counts = _masks(m, 4000)
    assert masks.dtype == bool and counts.dtype == np.int64
    assert np.array_equal(masks.sum((1, 2)), counts)
    assert counts.max() <= 0.4 * 140 and counts.min() >= 0.1 * 140
    rng = random.Random(0)
    want = np.stack(
        [_reference(rng, 14, 10, int(140 * rng.uniform(0.2, 0.4))) for _ in range(4000)]
    )

    def edges(a: np.ndarray) -> float:
        """Neighbouring patches that differ, per mask: how broken up the blocks are."""
        return float((a[:, 1:] != a[:, :-1]).sum((1, 2)).mean())

    assert abs(counts.mean() - want.sum((1, 2)).mean()) < 0.6
    assert abs(edges(masks) - edges(want)) < 0.6
    assert abs(edges(masks.swapaxes(1, 2)) - edges(want.swapaxes(1, 2))) < 0.6
    # (each patch is masked as often)
    assert abs(masks.mean(0) - want.mean(0)).max() < 0.045


def test_the_share_of_masked_images_is_p() -> None:
    _, counts = _masks(forebay.BlockMasks((14, 14), p=0.3), 4000)
    assert abs((counts > 0).mean() - 0.3) < 0.03
    assert (_masks(forebay.BlockMasks((14, 14), p=0.0), 64)[1] == 0).all()


def test_small_grids_end() -> None:
    for grid in ((1, 1), (1, 9), (2, 2)):
        masks, counts = _masks(forebay.BlockMasks(grid, ratio=(0.0, 1.0), p=1.0), 200)
        assert np.array_equal(masks.sum((1, 2)), counts)


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> forebay.Dataset:
    d: Path = tmp_path_factory.mktemp("masks")
    for i in range(22):
        Image.fromarray(np.full((40, 40, 3), i, np.uint8)).save(d / f"{i}.png")
    files = [str(d / f"{i}.png") for i in range(22)]
    forebay.index.table(
        str(d / "ds"), {"image": files}, file_columns={"image": forebay.index.File()}
    )
    return forebay.Dataset(str(d / "ds"))


def _run(p: forebay.Pipeline, device: str) -> list[dict[str, Any]]:
    pytest.importorskip("torch")
    return [b for _, b in p.to_torch(device).epoch(0)]


def _pipe(ds: forebay.Dataset, **kw: Any) -> forebay.Pipeline:
    plan = forebay.Plan(ds, global_batch_size=8, seed=1, last=forebay.Last.PARTIAL)
    images = [forebay.Image(name="a"), forebay.Image(name="b", random_group="b")]
    p = forebay.Pipeline(plan, *images)
    for n in "ab":
        p = p.transform(forebay.RandomResizedCrop(32), forebay.Normalize(), columns=[n])
    return p.block_masks(forebay.BlockMasks((8, 8), p=0.8, columns=("a", "b"), **kw))


@pytest.mark.parametrize("device", DEVICES)
def test_a_pipeline_delivers_masks_and_their_counts(ds: forebay.Dataset, device: str) -> None:
    batches = _run(_pipe(ds), device)
    assert [len(b["a"]) for b in batches] == [8, 8, 6]
    for b in batches:
        for n in "ab":
            mask, count = b[mask_of(n)], b[count_of(mask_of(n))]
            assert mask.shape == (len(b["a"]), 64) and mask.device == b[n].device
            assert str(mask.dtype) == "torch.bool"
            assert count.device.type == "cpu"
            assert np.array_equal(mask.sum(1).cpu().numpy(), count.numpy())
        assert not np.array_equal(b["a_mask"].cpu().numpy(), b["b_mask"].cpu().numpy())


def test_the_cpu_and_the_gpu_make_the_same_masks(ds: forebay.Dataset) -> None:
    if not GPU:
        pytest.skip("needs FOREBAY_GPU_TESTS=1")
    for x, y in zip(_run(_pipe(ds), "cpu"), _run(_pipe(ds), "cuda:0"), strict=True):
        for k in ("a_mask", "b_mask", "a_mask_count", "b_mask_count"):
            assert np.array_equal(x[k].numpy(), y[k].cpu().numpy())


def test_a_map_before_the_masks_leaves_them_unchanged(ds: forebay.Dataset) -> None:
    """The masks a stage makes after a `.map` are the delivery thread's."""
    plan = forebay.Plan(ds, global_batch_size=8, seed=1)
    p = forebay.Pipeline(plan, forebay.Image()).transform(forebay.Resize((32, 32)))
    m = forebay.BlockMasks((8, 8), p=1.0)
    for device in DEVICES:
        a = _run(p.block_masks(m), device)
        b = _run(p.map(lambda x: {**x, "y": x["image"]}).block_masks(m), device)
        for x, y in zip(a, b, strict=True):
            assert np.array_equal(x["image_mask"].cpu().numpy(), y["image_mask"].cpu().numpy())
            assert x["image_mask"].device == y["image_mask"].device


def test_settings_and_columns_are_checked(ds: forebay.Dataset) -> None:
    for kw, message in (
        ({"ratio": (0.5, 0.1)}, "ratio"),
        ({"ratio": (0.5, 1.5)}, "ratio"),
        ({"p": 1.5}, "p"),
        ({"aspect": 0.0}, "aspect"),
        ({"min_patches": 0}, "min_patches"),
    ):
        with pytest.raises(ValueError, match=message):
            forebay.BlockMasks((8, 8), **kw)
    with pytest.raises(ValueError, match="grid"):
        forebay.BlockMasks((0, 8))
    p = forebay.Pipeline(forebay.Plan(ds, global_batch_size=8, seed=0), forebay.Image())
    with pytest.raises(ValueError, match="'other' is not an image"):
        p.block_masks(forebay.BlockMasks((8, 8), columns=("other",)))
    with pytest.raises(ValueError, match="already"):
        p.block_masks(forebay.BlockMasks((8, 8))).block_masks(forebay.BlockMasks((4, 4)))
