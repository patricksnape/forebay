"""Stages of a join of images and tensors on its delivery thread: the batches Python would make."""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay

pytestmark = [
    pytest.mark.skipif(
        os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
    ),
    pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning"),
]

ROWS, SIDE = 20, 64
#: A row whose mask is truncated.
BAD = 5
NORM = forebay.Normalize((0.5, 0.5, 0.5), (0.25, 0.25, 0.25))
OPS = (
    forebay.RandomResizedCrop(48),
    forebay.HFlip(),
    forebay.ColorJitter(0.4, 0.4, 0.4),
    NORM,
)


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    root = tmp_path_factory.mktemp("join-stages")
    rng = np.random.default_rng(0)
    columns = ("image", "right", "mask", "depth", "points")
    table: dict[str, list[Any]] = {c: [] for c in (*columns, "label")}
    for r in range(ROWS):
        made = {
            "mask": rng.integers(0, 9, (SIDE, SIDE), np.uint8).tobytes(),
            "depth": rng.random((SIDE, SIDE), np.float32).tobytes(),
            "points": (rng.random((5, 2), np.float32) * SIDE).tobytes(),
        }
        if r == BAD:
            made["mask"] = b"?"
        for c in columns:
            path = root / f"{c}{r}"
            if c in made:
                path.write_bytes(made[c])
            else:
                pixels = rng.integers(0, 255, (SIDE, SIDE, 3), np.uint8)
                path = path.with_suffix(".png")
                Image.fromarray(pixels).save(path)
            table[c].append(str(path))
        table["label"].append(r % 4)
    forebay.index.table(
        str(root / "ds"), table, file_columns={c: forebay.index.File() for c in columns}
    )
    return str(root / "ds")


def follower(column: str, dtype: forebay.DType, shape: tuple[int, ...], role: forebay.Role) -> Any:
    return forebay.Tensor(column, dtype=dtype, shape=shape, role=role, belongs_to="image")


MASK = follower("mask", forebay.DType.UINT8, (SIDE, SIDE), forebay.Role.MASK)
DEPTH = follower("depth", forebay.DType.FLOAT32, (SIDE, SIDE), forebay.Role.DEPTH)
POINTS = follower("points", forebay.DType.FLOAT32, (5, 2), forebay.Role.POINTS)


def pipe(ds: str, *sources: Any, ops: Any = OPS, zero: bool = False, **plan: Any) -> Any:
    plan = {"global_batch_size": 6, "seed": 3, **plan}
    p = forebay.Pipeline(
        forebay.Plan(forebay.Dataset(ds), **plan),
        forebay.Image(),
        *sources,
        forebay.Fields("label"),
    )
    images = [s.column for s in sources if isinstance(s, forebay.Image)]
    failures = {"on_failure": forebay.OnFailure.ZERO} if zero else {}
    return p.transform(*ops, columns=["image", *images]).to_torch("cuda:0", **failures)


def both(p: Any, stages: int = 2) -> list[Any]:
    """The batches of two epochs, checked against those of the stages run from Python."""
    import copy

    import torch

    assert p._native_prefix() == stages == len(p._maps)
    q = copy.copy(p)
    object.__setattr__(q, "_state", dict(p._state))
    object.__setattr__(q, "_native_prefix", lambda: 0)
    got, want = ([b for e in (0, 1) for _, b in x.epoch(e)] for x in (p, q))
    assert len(got) == len(want) > 0
    for g, w in zip(got, want):
        assert g.keys() == w.keys()
        for k in g:
            if isinstance(g[k], torch.Tensor):
                assert g[k].dtype == w[k].dtype and torch.equal(g[k], w[k]), k
            else:
                np.testing.assert_array_equal(g[k], w[k], err_msg=k)
    return got


@pytest.mark.parametrize("zero", [False, True], ids=["replace", "zero"])
@pytest.mark.parametrize("last", [forebay.Last.WRAP, forebay.Last.PARTIAL])
def test_followers_move_with_the_image(dataset_dir: str, last: forebay.Last, zero: bool) -> None:
    got = both(pipe(dataset_dir, MASK, DEPTH, POINTS, last=last, zero=zero))
    assert got[0]["mask"].shape[1:] == got[0]["image"].shape[2:] == (48, 48)
    assert sum(b["failures"] for b in got) >= 2
    if last is forebay.Last.PARTIAL:
        assert {len(b["row"]) for b in got} == {6, 2}


def test_two_images_share_their_draws(dataset_dir: str) -> None:
    got = both(pipe(dataset_dir, forebay.Image("right"), MASK))
    assert got[0]["right"].dtype.is_floating_point


def test_mixup_after_a_join(dataset_dir: str) -> None:
    p = pipe(dataset_dir, DEPTH).mixup(forebay.Mixup(num_classes=4, cutmix_alpha=1.0))
    assert both(p, stages=3)[0]["target"].shape == (6, 4)


AFFINE = forebay.RandomAffine(20, (0.1, 0.1))
CROP = forebay.RandomScaleCrop((32, 32))


@pytest.mark.parametrize("ops", [OPS, (AFFINE, NORM)], ids=["crop", "affine"])
def test_heatmaps_follow_the_moved_points(dataset_dir: str, ops: Any) -> None:
    hm = forebay.Heatmaps(sigma=2.0, stride=4, contours=((True, (0, 1, 2)),))
    p = pipe(dataset_dir, POINTS, ops=ops).heatmaps(hm)
    side = 48 if ops is OPS else SIDE
    got = both(p, stages=len(p._maps))
    assert got[0]["heatmap"].shape == (6, 5, side // 4, side // 4)
    assert got[0]["heatmap"].amax() > 0.5
    names = [n for n, _, _ in p._state["stats"]["join"].stage_times()]
    assert names[-1] == "HeatmapStage"


def test_a_size_heatmaps_cannot_take_raises(dataset_dir: str) -> None:
    p = pipe(dataset_dir, POINTS).heatmaps(forebay.Heatmaps(stride=5))
    with pytest.raises(ValueError, match="not a multiple of stride 5"):
        next(iter(p))


@pytest.fixture(scope="module")
def sizes_dir(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Images of several shapes, each with points."""
    root = tmp_path_factory.mktemp("sizes")
    rng = np.random.default_rng(0)
    table: dict[str, list[Any]] = {"image": [], "points": [], "label": []}
    for r in range(ROWS):
        w, h = ((64, 64), (96, 48), (48, 80))[r % 3]
        Image.fromarray(rng.integers(0, 255, (h, w, 3), np.uint8)).save(root / f"{r}.png")
        (root / f"{r}.points").write_bytes((rng.random((5, 2), np.float32) * 48).tobytes())
        table["image"].append(str(root / f"{r}.png"))
        table["points"].append(str(root / f"{r}.points"))
        table["label"].append(r % 4)
    files = {c: forebay.index.File() for c in ("image", "points")}
    forebay.index.table(str(root / "ds"), table, file_columns=files)
    return str(root / "ds")


SHORT = forebay.ResizeShortestEdge((40, 56), max_size=80, divisibility=16)
#: With a window, a batch's canvas fits its largest image; without one, the largest possible.
WINDOWS = [None, forebay.StorageWindow(reuse=1, block_mb=1)]


def canvases(batches: list[Any]) -> set[Any]:
    return {tuple(b["image"].shape[2:]) for b in batches}


@pytest.mark.parametrize("window", WINDOWS, ids=["", "window"])
@pytest.mark.parametrize("last", [forebay.Last.WRAP, forebay.Last.PARTIAL])
@pytest.mark.parametrize("then", [(), (AFFINE,), (CROP,)], ids=["", "affine", "crop"])
def test_short_edge_canvases(
    sizes_dir: str, then: Any, last: forebay.Last, window: forebay.StorageWindow | None
) -> None:
    ops = (SHORT, forebay.HFlip(), *then, forebay.ColorJitter(0.4, 0.4, 0.4), NORM)
    plan = {"last": last, "global_batch_size": 3, "window": window}
    joined = pipe(sizes_dir, POINTS, ops=ops, **plan)
    got = both(joined, stages=len(joined._maps))
    if then == (CROP,):
        assert canvases(got) == {(32, 32)}
    elif window is None:
        assert canvases(got) == {(80, 80)}
    else:
        assert len(canvases(got)) > 1
    both(pipe(sizes_dir, ops=ops, **plan), stages=1)


@pytest.mark.parametrize("window", WINDOWS, ids=["", "window"])
def test_mixup_and_heatmaps_of_short_edge_canvases(
    sizes_dir: str, window: forebay.StorageWindow | None
) -> None:
    plan = {"global_batch_size": 2, "window": window}
    both(
        pipe(sizes_dir, ops=(SHORT, NORM), **plan).mixup(
            forebay.Mixup(num_classes=4, cutmix_alpha=1.0)
        )
    )
    p = pipe(sizes_dir, POINTS, ops=(SHORT, NORM), **plan).heatmaps(forebay.Heatmaps(stride=4))
    # (heatmaps need the canvas before the loop starts)
    assert p._native_prefix() == len(p._maps) - (window is not None)
    for _, b in p.epoch(0):
        assert b["heatmap"].shape[2:] == tuple(s // 4 for s in b["image"].shape[2:])


def test_ranks_get_their_own_batches(dataset_dir: str) -> None:
    for rank in (0, 1):
        both(pipe(dataset_dir, MASK, world_size=2, rank=rank))


def test_leaving_a_loop_early_ends_the_thread(dataset_dir: str) -> None:
    import threading

    p = pipe(dataset_dir, MASK)
    for _ in range(3):
        it = iter(p)
        next(it)
        it.close()
    assert not [t for t in threading.enumerate() if "deliver" in t.name]
    assert p._state["stats"]["join"].stage_times()[1][0] == "Augment"
