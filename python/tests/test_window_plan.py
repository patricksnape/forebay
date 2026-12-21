"""A window plan's grouping belongs to the plan: the columns named to size its windows decide its
blocks and batches, whichever sources the pipeline binds, and one window plan, built once, serves
the preview, the epoch bounds, every lane of a join and a resume.

`StorageWindow(columns=)` names the columns; without it every stored column sizes the windows."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")

#: Rows, each row's mask bytes, and the window (a few rows per 1 MiB block, two blocks per 2 MiB
#: pool).
ROWS, MASK, BATCH = 32, 256 * 1024, 4


@pytest.fixture(scope="module")
def ds(tmp_path_factory: pytest.TempPathFactory) -> str:
    """32 rows: an image of grey r and a 256 KiB mask of byte r."""
    root = tmp_path_factory.mktemp("window-plan")
    table: dict[str, list[Any]] = {"image": [], "mask": []}
    for r in range(ROWS):
        image, mask = root / f"{r}.png", root / f"{r}.bin"
        Image.new("RGB", (16, 16), (r, r, r)).save(image)
        mask.write_bytes(bytes([r]) * MASK)
        table["image"].append(str(image))
        table["mask"].append(str(mask))
    forebay.index.table(
        str(root / "ds"),
        table,
        file_columns={"image": forebay.index.File(), "mask": forebay.index.File()},
    )
    return str(root / "ds")


def _plan(ds: str, window: forebay.StorageWindow, **kw: Any) -> forebay.Plan:
    return forebay.Plan(forebay.Dataset(ds), global_batch_size=BATCH, seed=0, window=window, **kw)


def _window(**kw: Any) -> forebay.StorageWindow:
    return forebay.StorageWindow(**({"reuse": 1, "pool_mb": 2, "block_mb": 1} | kw))


def _pipe(
    ds: str, mask: bool, window: forebay.StorageWindow, device: str = "cpu", **kw: Any
) -> forebay.Pipeline:
    mask_src = (forebay.Tensor("mask", dtype=forebay.DType.UINT8, shape=(MASK,)),) if mask else ()
    pipe = forebay.Pipeline(_plan(ds, window, **kw), forebay.Image(), *mask_src).transform(
        forebay.Resize((16, 16))
    )
    return pipe.to_torch("cuda:0") if device == "gpu" else pipe.to_numpy()


def _host(x: Any) -> np.ndarray:
    return np.asarray(x.cpu() if hasattr(x, "cpu") else x)


def _delivered(pipe: forebay.Pipeline, epoch: int = 0) -> list[list[int]]:
    out = []
    for _, b in pipe.epoch(epoch):
        rows = _host(b["row"])
        np.testing.assert_array_equal(_host(b["image"]).reshape(len(rows), -1)[:, 0], rows)
        if "mask" in b:
            np.testing.assert_array_equal(_host(b["mask"])[:, 0], rows)
        out.append(rows.tolist())
    return out


def _previewed(pipe: forebay.Pipeline, epoch: int = 0) -> list[list[int]]:
    a, b = pipe.plan.epoch_bounds(epoch)
    s = pipe.view(steps=b - a, start=a).samples
    return [s["row"][s["step"] == t].tolist() for t in range(a, b)]


def _stored(ds: str, columns: tuple[str, ...]) -> list[int]:
    """Each row's stored bytes over `columns`, from the files the rows were indexed from (not the
    manifest)."""
    ext = {"image": "png", "mask": "bin"}
    return [
        sum(os.path.getsize(Path(ds).parent / f"{r}.{ext[c]}") for c in columns)
        for r in range(ROWS)
    ]


def _blocks(lens: list[int], block: int) -> list[int]:
    """Runs of adjacent rows up to `block` bytes (a row larger than a block is a block of its
    own)."""
    out = [0]
    for n in lens:
        if out[-1] and out[-1] + n > block:
            out.append(0)
        out[-1] += n
    return out


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_named_columns_decide_the_grouping_whatever_the_pipeline_binds(
    ds: str, device: str
) -> None:
    """The image alone and the image joined with its mask plan, preview and deliver the same
    batches, whether the plan names both columns or none (every stored column); naming the image
    alone groups by its bytes and differs."""
    if device == "gpu":
        if os.environ.get("FOREBAY_GPU_TESTS") != "1":
            pytest.skip("needs FOREBAY_GPU_TESTS=1")
        pytest.importorskip("torch")
    sized = _window(columns=("image", "mask"))
    alone, joined = _pipe(ds, False, sized, device), _pipe(ds, True, sized, device)
    want = _previewed(joined)
    assert _previewed(alone) == want
    assert _delivered(alone) == want == _delivered(joined)
    assert sorted(r for b in want for r in b) == list(range(ROWS))  # (reuse=1: every row once)
    assert _previewed(_pipe(ds, True, _window(), device)) == want  # (every stored column: the same)
    assert _previewed(_pipe(ds, False, _window(), device)) == want
    assert (
        _previewed(_pipe(ds, False, _window(columns=("image",)), device)) != want
    )  # (the image's bytes alone)


def test_the_blocks_are_cut_by_the_named_columns(ds: str) -> None:
    """The shared plan's blocks are runs of rows up to block_mb of the named columns' stored
    bytes."""
    for cols in (("image",), ("mask",), ("image", "mask")):
        plan = _pipe(ds, False, _window(columns=cols))._shared_window_plan()
        assert plan is not None and plan.units == ROWS
        assert plan.block_bytes == _blocks(_stored(ds, cols), 1 << 20), cols


def test_one_window_plan_serves_preview_bounds_lanes_and_copies(ds: str) -> None:
    """The pipeline builds its window plan once: the planner that counts epochs, every lane of a
    join and a copy that iterates from a step all hold that very plan, and the copy delivers the
    steps the preview shows."""
    pipe = _pipe(ds, True, _window(columns=("image", "mask")))
    shared = pipe._shared_window_plan()
    assert shared is not None
    pipe._epoch_bounds(0)  # (the pipeline's own planner)
    assert pipe._state["_planner"].window_plan.same(shared)
    for _, sub in pipe._lane_subs():
        assert sub._window_plan is not None and sub._window_plan.same(shared)
        assert sub._planner().window_plan.same(shared)
    view = _previewed(pipe)
    for t in (0, 3, len(view) - 1):
        assert _host(pipe.batch_at(t)["row"]).tolist() == view[t]


def test_a_resume_continues_the_same_grouping(ds: str) -> None:
    """A pipeline built afresh from a state saved half way through delivers the rest of the epoch's
    batches, and every epoch matches its preview."""
    sized = _window(reuse=2, columns=("image", "mask"))
    pipe = _pipe(ds, True, sized, weights=np.full(ROWS, 1.5))
    want = _previewed(pipe)
    half = len(want) // 2
    got, state = [], None
    it = pipe.epoch(0)
    for i, (_, b) in enumerate(it):
        got.append(_host(b["row"]).tolist())
        if i + 1 == half:
            state = pipe.state_dict()
    assert got == want and state is not None
    again = _pipe(ds, True, sized, weights=np.full(ROWS, 1.5))
    again.load_state_dict(state)
    assert _delivered(again) == want[half:]
    assert _delivered(pipe, 1) == _previewed(pipe, 1)


def test_the_sizing_columns_default_to_every_stored_column(ds: str, tmp_path: Path) -> None:
    """With no column named, every stored column sizes the windows; a column the dataset does not
    store raises, as do named columns under a lane that does not read a shared window plan."""
    assert _window()._columns_of(forebay.Dataset(ds)) == ("image", "mask")
    with pytest.raises(ValueError, match="no stored column"):
        _pipe(ds, False, _window(columns=("depth",))).plan.epoch_bounds(0)
    Image.new("RGB", (16, 16)).save(tmp_path / "0.png")
    forebay.index.table(
        str(tmp_path / "one"),
        {"image": [str(tmp_path / "0.png")] * 8},
        file_columns={"image": forebay.index.File()},
    )
    one = _pipe(str(tmp_path / "one"), False, _window())
    assert one.plan.window is not None and one.plan.window._columns_of(one.plan.dataset) == (
        "image",
    )
    assert sorted(r for _, b in one.epoch(0) for r in _host(b["row"]).tolist()) == list(range(8))
    audio = forebay.Pipeline(_plan(ds, _window(columns=("image",))), forebay.Audio("image"))
    with pytest.raises(
        ValueError, match="rows of images, tensors, decoded and raw byte columns only"
    ):
        audio._spec_kw()
