"""A join of several lanes delivers one example per slot across its outputs, with failures resolved
across lanes.

Images beside a tensor are joined natively: both lanes take one plan's groups, an unreadable image
keeps its slot (it does not skip to the next item) and is reported like a corrupt tensor, and the
join replaces the failed example, whole, in both lanes, counting it once. Later steps keep their
positions and a checkpoint resumes them. Several cameras are checked before their failures resolve:
cameras that read different clips raise before the step is delivered, and the checkpoint still names
that step."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")


@pytest.fixture(scope="module")
def rows(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Nine rows: an image of grey r and a raw int32 r; row 1's raw tensor is truncated (one
    byte)."""
    root = tmp_path_factory.mktemp("join")
    table: dict[str, list[Any]] = {"image": [], "raw": [], "label": []}
    for r in range(9):
        image, raw = root / f"{r}.png", root / f"{r}.raw"
        Image.new("RGB", (12, 12), (r, r, r)).save(image)
        raw.write_bytes(b"?" if r == 1 else np.array([r], "<i4").tobytes())
        table["image"].append(str(image))
        table["raw"].append(str(raw))
        table["label"].append(r)
    forebay.index.table(
        str(root / "ds"),
        table,
        file_columns={"image": forebay.index.File(), "raw": forebay.index.File()},
    )
    return str(root / "ds")


#: Plan orders: row 1 is the first step's last example. After it, distinct rows, or row 7 repeated
#: (repeats can hide a shift from a comparison of rows alone).
ORDERS = {"distinct": [4, 5, 6, 1, 7, 8, 3, 2, 0], "repeated": [4, 5, 6, 1, 7, 7, 7, 7, 7]}
#: An order without row 1: no lane fails.
CLEAN = [4, 5, 6, 7, 8, 3, 2, 0]


def _joined(ds: str, order: list[int], prefetch: int | None = None) -> forebay.Pipeline:
    plan = forebay.Plan(forebay.Dataset(ds), global_batch_size=4, order=forebay.Order(order))
    tuning = (
        None
        if prefetch is None
        else forebay.Tuning(loader=forebay.tuning.Loader(prefetch=prefetch))
    )
    return (
        forebay.Pipeline(
            plan,
            forebay.Image(),
            forebay.Tensor("raw", dtype=forebay.DType.INT32, shape=(1,)),
            forebay.Fields("label"),
        )
        .transform(forebay.Resize((12, 12)))
        .to_numpy(tuning=tuning)
    )


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("mode", ["epoch", "steps", "steps-prefetch"])
def test_an_image_read_failure_beside_a_failed_tensor_is_one_replaced_example(
    rows: str, order: str, mode: str
) -> None:
    """Row 1's image read fails and its tensor is truncated: one failed example, replaced in both
    lanes by slot 0; step 1 keeps positions 4..7, and a checkpoint after step 0 resumes step 1 as
    the uninterrupted run delivers it."""
    pipe = _joined(rows, ORDERS[order], prefetch=2 if mode == "steps-prefetch" else None)
    forebay._forebay.inject_failures(io_rows=[1])
    try:
        it = pipe.epoch(0) if mode == "epoch" else pipe.steps()
        try:
            s0, b0 = next(it)
            state = pipe.state_dict()
            s1, b1 = next(it)
        finally:
            it.close()
        again = _joined(rows, ORDERS[order])
        again.load_state_dict(state)
        it2 = again.epoch(0) if mode == "epoch" else again.steps()
        try:
            r1, c1 = next(it2)
        finally:
            it2.close()
    finally:
        forebay._forebay.inject_failures()
    first = ORDERS[order][:4]
    assert (s0, int(b0["failures"])) == (0, 1)
    assert b0["row"].tolist() == [*first[:3], first[0]] and b0["position"].tolist() == [0, 1, 2, 0]
    # One example per slot: the image's grey level, the tensor and the row agree.
    for b in (
        b0,
        b1,
        c1,
    ):
        np.testing.assert_array_equal(np.asarray(b["raw"]).reshape(-1), b["row"])
        np.testing.assert_array_equal(np.asarray(b["image"])[:, 0, 0, 0], b["row"])
        np.testing.assert_array_equal(np.asarray(b["label"]), b["row"])
    assert state["step"] == 1
    assert s1 == r1 == 1 and b1["position"].tolist() == c1["position"].tolist() == [4, 5, 6, 7]
    assert b1["row"].tolist() == c1["row"].tolist() == ORDERS[order][4:8]


def test_an_image_read_failure_alone_is_replaced_in_every_lane(rows: str) -> None:
    order = [4, 5, 6, 7, 8, 3, 2, 0]
    forebay._forebay.inject_failures(io_rows=[6])
    try:
        (s, b), (_, b1) = list(_joined(rows, order).epoch(0))
    finally:
        forebay._forebay.inject_failures()
    assert int(b["failures"]) == 1 and b["row"].tolist() == [4, 5, 7, 7]
    np.testing.assert_array_equal(np.asarray(b["raw"]).reshape(-1), b["row"])
    np.testing.assert_array_equal(np.asarray(b["image"])[:, 0, 0, 0], b["row"])
    assert b1["position"].tolist() == [4, 5, 6, 7] and int(b1["failures"]) == 0


def test_a_join_without_failures_is_unchanged(rows: str) -> None:
    got = [(s, b["row"].tolist(), b["position"].tolist()) for s, b in _joined(rows, CLEAN).epoch(0)]
    assert got == [(0, [4, 5, 6, 7], [0, 1, 2, 3]), (1, [8, 3, 2, 0], [4, 5, 6, 7])]


def test_a_failed_tensor_alone_is_still_replaced_whole(rows: str) -> None:
    """The tensor lane's failed slot takes a healthy example in every lane, counted
    once."""
    (s, b), *_ = list(_joined(rows, ORDERS["distinct"][:8]).epoch(0))
    assert s == 0 and int(b["failures"]) == 1
    assert 1 not in b["row"].tolist()
    np.testing.assert_array_equal(np.asarray(b["raw"]).reshape(-1), b["row"])
    np.testing.assert_array_equal(np.asarray(b["image"])[:, 0, 0, 0], b["row"])


def test_a_standalone_image_lane_keeps_an_unreadable_image_s_slot(rows: str) -> None:
    """Without a join too, an unreadable image fails in its slot: the next step starts at its
    planned position, and a checkpoint resumes there."""
    plan = forebay.Plan(
        forebay.Dataset(rows), global_batch_size=4, order=forebay.Order(ORDERS["distinct"])
    )
    pipe = forebay.Pipeline(plan, forebay.Image()).transform(forebay.Resize((12, 12))).to_numpy()
    forebay._forebay.inject_failures(io_rows=[1])
    try:
        it = pipe.steps()
        _, b = next(it)
        state = pipe.state_dict()
        _, b1 = next(it)
        it.close()
        again = (
            forebay.Pipeline(plan, forebay.Image()).transform(forebay.Resize((12, 12))).to_numpy()
        )
        again.load_state_dict(state)
        it2 = again.steps()
        _, r1 = next(it2)
        it2.close()
    finally:
        forebay._forebay.inject_failures()
    first = ORDERS["distinct"][:4]
    assert b["row"].tolist() == [*first[:3], first[0]] and int(b["failures"]) == 1
    assert b1["position"].tolist() == [4, 5, 6, 7]
    assert (
        r1["row"].tolist() == b1["row"].tolist()
        and r1["position"].tolist() == b1["position"].tolist()
    )


def test_a_caught_join_error_then_a_new_pipeline_finishes(rows: str) -> None:
    """A step whose every example failed raises (on_failure=REPLACE) and shuts its lanes down, and a
    new pipeline opened straight after runs (bounded: a process that hangs fails the test)."""
    code = f"""
        import warnings
        warnings.simplefilter("ignore")
        import forebay
        def pipe(order):
            plan = forebay.Plan(forebay.Dataset({rows!r}), global_batch_size=4, order=forebay.Order(order))
            return (forebay.Pipeline(plan, forebay.Image(),
                                     forebay.Tensor("raw", dtype=forebay.DType.INT32, shape=(1,)))
                    .transform(forebay.Resize((12, 12))).to_numpy())
        for _ in range(6):
            forebay._forebay.inject_failures(io_rows=[4, 5, 6])  # (with row 1's truncated tensor: all of step 0)
            try:
                for _ in pipe({ORDERS["distinct"]!r}).epoch(0):
                    raise AssertionError("a lost step was delivered")
            except RuntimeError as e:
                assert "every sample of step 0 failed" in str(e), e
            finally:
                forebay._forebay.inject_failures()
            assert len(list(pipe({CLEAN!r}).epoch(0))) == 2
        print("ok")
        """  # noqa: E501
    out = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr[-3000:]


@pytest.fixture(scope="module")
def cameras(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Six one-second videos as two cameras (`media`, `side`); the side camera's file of row 1 is
    removed after indexing, so only that camera fails to read it."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg")
    d = tmp_path_factory.mktemp("cameras")
    media, side = [], []
    for i in range(6):
        for name, out in (("m", media), ("s", side)):
            p = str(d / f"{name}{i}.mp4")
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    f"testsrc2=duration=1:size=64x48:rate=16,hue=h={60 * i}",
                    "-c:v",
                    "libx264",
                    "-g",
                    "8",
                    "-pix_fmt",
                    "yuv420p",
                    p,
                ],
                check=True,
            )
            out.append(p)
    forebay.index.table(
        str(d / "ds"),
        {"media": media, "side": side, "label": list(range(6))},
        file_columns={"media": forebay.index.File(), "side": forebay.index.File()},
    )
    os.remove(side[1])
    return str(d / "ds")


def test_a_clip_one_camera_cannot_read_is_replaced_in_every_camera(cameras: str) -> None:
    """The cameras join natively over one shared clip plan: a clip the side camera cannot read (its
    file is gone) fails in that camera only, and the join replaces it, whole, by another clip of the
    step in both cameras, so the cameras never read different clips. Reference: the slot's every
    output is its donor's, and the failure counts once."""
    plan = forebay.Plan(
        forebay.Dataset(cameras),
        global_batch_size=3,
        order=forebay.Order([0, 1, 2, 3, 4, 5]),
        units=forebay.Clips(frames=2),
    )
    pipe = forebay.Pipeline(
        plan,
        forebay.Video(name="media"),
        forebay.Video("side", name="side"),
        forebay.Fields("label"),
    ).to_numpy()
    steps = list(pipe.epoch(0))
    assert [s for s, _ in steps] == [0, 1]
    b = steps[0][1]
    assert b["failures"] == 1 and steps[1][1]["failures"] == 0
    src = list(range(3))
    for slot, j in b["replaced"]:
        src[slot] = j
    assert src[1] != 1 and 1 not in b["row"].tolist()
    assert b["row"].tolist() == [[0, 1, 2][j] for j in src]
    for k in (
        "media",
        "side",
        forebay.keys.camera_key("media", "frame"),
        forebay.keys.camera_key("side", "frame"),
        "unit",
        "position",
        "label",
    ):
        np.testing.assert_array_equal(np.asarray(b[k])[1], np.asarray(b[k])[src[1]], err_msg=k)
    assert steps[1][1]["row"].tolist() == [3, 4, 5]


def test_cameras_without_failures_are_unchanged(cameras: str, tmp_path: Path) -> None:
    plan = forebay.Plan(
        forebay.Dataset(cameras),
        global_batch_size=3,
        order=forebay.Order([0, 2, 3, 4, 5, 0]),
        units=forebay.Clips(frames=2),
    )
    two = forebay.Pipeline(plan, forebay.Video(name="media"), forebay.Video("side", name="side"))
    got = [b["row"].tolist() for _, b in two.to_numpy().epoch(0)]
    assert got == [[0, 2, 3], [4, 5, 0]]


# A join on a storage window: every lane reads one shared window plan.

#: Rows of the windowed join, and each row's tensor bytes (a few rows per 1 MiB block, two blocks
#: per 2 MiB pool).
WINDOW_ROWS, MASK = 32, 256 * 1024


@pytest.fixture(scope="module")
def windowed(tmp_path_factory: pytest.TempPathFactory) -> str:
    """32 rows: an image of grey r and a 256 KiB tensor of byte r."""
    root = tmp_path_factory.mktemp("join-window")
    table: dict[str, list[Any]] = {"image": [], "mask": []}
    for r in range(WINDOW_ROWS):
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


def _device(device: str) -> None:
    if device == "gpu":
        if os.environ.get("FOREBAY_GPU_TESTS") != "1":
            pytest.skip("needs FOREBAY_GPU_TESTS=1")
        pytest.importorskip("torch")


def _window_join(
    ds: str, device: str, image: bool = True, tensor: bool = True, **plan: Any
) -> forebay.Pipeline:
    p = forebay.Plan(
        forebay.Dataset(ds),
        global_batch_size=4,
        seed=0,
        window=forebay.StorageWindow(reuse=1, pool_mb=2, block_mb=1),
        **plan,
    )
    sources = ([forebay.Image()] if image else []) + (
        [forebay.Tensor("mask", dtype=forebay.DType.UINT8, shape=(MASK,))] if tensor else []
    )
    pipe = forebay.Pipeline(p, *sources)
    if image:
        pipe = pipe.transform(forebay.Resize((16, 16)))
    return pipe.to_torch("cuda:0") if device == "gpu" else pipe.to_numpy()


def _host(x: Any) -> np.ndarray:
    return np.asarray(x.cpu() if hasattr(x, "cpu") else x)


def _one_example_per_slot(b: dict[str, Any]) -> None:
    """The image's grey level, the tensor's byte and the row agree in every slot."""
    rows = _host(b["row"])
    np.testing.assert_array_equal(_host(b["image"]).reshape(len(rows), -1)[:, 0], rows)
    np.testing.assert_array_equal(_host(b["mask"])[:, 0], rows)


def _rows(pipe: forebay.Pipeline, steps: int) -> list[list[int]]:
    it = pipe.epoch(0)
    try:
        return [_host(b["row"]).tolist() for _, (_, b) in zip(range(steps), it)]
    finally:
        it.close()


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_a_windowed_join_delivers_its_preview(windowed: str, device: str) -> None:
    """Image and tensor on one storage window: delivery is the plan view, every step, and with
    reuse=1 the epoch holds every row once; the image alone previews and delivers its own
    (image-sized) windows the same way."""
    _device(device)
    pipe = _window_join(windowed, device)
    view = pipe.plan.view(steps=WINDOW_ROWS // 4).samples["row"].reshape(-1, 4).tolist()
    got = []
    for _, b in pipe.epoch(0):
        _one_example_per_slot(b)
        assert int(b["failures"]) == 0
        got.append(_host(b["row"]).tolist())
    assert got == view and sorted(r for rows in got for r in rows) == list(range(WINDOW_ROWS))
    alone = _window_join(windowed, device, tensor=False)
    assert _rows(alone, 3) == alone.plan.view(steps=3).samples["row"].reshape(-1, 4).tolist()


def test_a_windowed_join_resumes_mid_window(windowed: str) -> None:
    """A checkpoint taken inside a window (its second step still to come) resumes that step and the
    rest as the uninterrupted run delivers them."""
    pipe = _window_join(windowed, "cpu")
    windows = pipe.plan.view(steps=WINDOW_ROWS // 4).steps["window"].tolist()
    # Step k: its window's second.
    k = next(s for s in range(1, len(windows)) if windows[s] == windows[s - 1])
    it = pipe.steps()
    try:
        before = [_host(next(it)[1]["row"]).tolist() for _ in range(k)]
        state = pipe.state_dict()
        rest = [(s, _host(b["row"]).tolist()) for _, (s, b) in zip(range(3), it)]
    finally:
        it.close()
    again = _window_join(windowed, "cpu")
    again.load_state_dict(state)
    it2 = again.steps()
    try:
        resumed = [(s, _host(b["row"]).tolist()) for _, (s, b) in zip(range(3), it2)]
    finally:
        it2.close()
    assert state["step"] == k and len(before) == k
    assert resumed == rest and resumed[0][0] == k


def test_windowed_join_ranks_split_the_single_rank_plan(windowed: str) -> None:
    """Two ranks of a windowed join each deliver their half of every step of the one-rank plan."""
    whole = _rows(_window_join(windowed, "cpu"), 4)
    for rank in range(2):
        got = _rows(_window_join(windowed, "cpu", world_size=2, rank=rank), 4)
        assert got == [rows[2 * rank : 2 * rank + 2] for rows in whole]


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_a_failed_image_in_a_windowed_join_is_replaced_in_both_lanes(
    windowed: str, device: str
) -> None:
    """An unreadable image keeps its slot, and the join replaces the example, whole, in both lanes
    (counted once)."""
    _device(device)
    pipe = _window_join(windowed, device)
    planned = pipe.plan.view(steps=2).samples["row"].reshape(-1, 4).tolist()
    bad = planned[0][2]
    forebay._forebay.inject_failures(io_rows=[bad])
    try:
        it = pipe.epoch(0)
        try:
            (s0, b0), (s1, b1) = next(it), next(it)
        finally:
            it.close()
    finally:
        forebay._forebay.inject_failures()
    assert (s0, s1, int(b0["failures"]), int(b1["failures"])) == (0, 1, 1, 0)
    rows0 = _host(b0["row"]).tolist()
    assert bad not in rows0 and rows0[:2] == planned[0][:2] and rows0[3] == planned[0][3]
    assert _host(b1["row"]).tolist() == planned[1]
    for b in (b0, b1):
        _one_example_per_slot(b)
