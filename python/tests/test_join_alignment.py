"""A join of several lanes delivers one example per slot across its outputs, with failures resolved across lanes.

Images beside a tensor are joined natively: both lanes take one plan's groups, an unreadable image keeps its slot
(it does not skip to the next item) and is reported like a corrupt tensor, and the join replaces the failed
example, whole, in both lanes, counting it once. Later steps keep their positions and a checkpoint resumes them.
Several cameras are checked before their failures resolve: cameras that read different clips raise before the step
is delivered, and the checkpoint still names that step."""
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
    """Nine rows: an image of grey r and a raw int32 r; row 1's raw tensor is truncated (one byte)."""
    root = tmp_path_factory.mktemp("join")
    table: dict[str, list[Any]] = {"image": [], "raw": [], "label": []}
    for r in range(9):
        image, raw = root / f"{r}.png", root / f"{r}.raw"
        Image.new("RGB", (12, 12), (r, r, r)).save(image)
        raw.write_bytes(b"?" if r == 1 else np.array([r], "<i4").tobytes())
        table["image"].append(str(image))
        table["raw"].append(str(raw))
        table["label"].append(r)
    forebay.index.table(str(root / "ds"), table, files={"image": forebay.index.File(), "raw": forebay.index.File()})
    return str(root / "ds")


#: Plan orders: row 1 is the first step's last example. After it, distinct rows, or row 7 repeated (repeats can
#: hide a shift from a comparison of rows alone).
ORDERS = {"distinct": [4, 5, 6, 1, 7, 8, 3, 2, 0], "repeated": [4, 5, 6, 1, 7, 7, 7, 7, 7]}
#: An order without row 1: no lane fails.
CLEAN = [4, 5, 6, 7, 8, 3, 2, 0]


def _joined(ds: str, order: list[int], prefetch: int | None = None) -> forebay.Pipeline:
    plan = forebay.Plan(forebay.Dataset(ds), global_batch_size=4, order=forebay.Order(order))
    tuning = None if prefetch is None else forebay.Tuning(loader=forebay.tuning.Loader(prefetch=prefetch))
    return (forebay.Pipeline(plan).image().transform(forebay.Resize((12, 12)))
            .tensor("raw", forebay.DType.INT32, (1,)).to_numpy(tuning=tuning))


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("mode", ["epoch", "steps", "steps-prefetch"])
def test_an_image_read_failure_beside_a_failed_tensor_is_one_replaced_example(rows: str, order: str,
                                                                               mode: str) -> None:
    """Row 1's image read fails and its tensor is truncated: one failed example, replaced in both lanes by slot 0;
    step 1 keeps positions 4..7, and a checkpoint after step 0 resumes step 1 as the uninterrupted run delivers it."""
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
    assert (s0, int(b0["failures"]), int(b0["skipped"])) == (0, 1, 0)
    assert b0["row"].tolist() == [*first[:3], first[0]] and b0["position"].tolist() == [0, 1, 2, 0]
    for b in (b0, b1, c1):  # (one example per slot: the image's grey level, the tensor and the row agree)
        np.testing.assert_array_equal(np.asarray(b["raw"]).reshape(-1), b["row"])
        np.testing.assert_array_equal(np.asarray(b["image"])[:, 0, 0, 0], b["row"])
        np.testing.assert_array_equal(np.asarray(b["label"]), b["row"])
    assert state["step"] == 1 and "position" not in state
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
    """No lane skips: the tensor lane's failed slot takes a healthy example in every lane, counted once."""
    (s, b), *_ = list(_joined(rows, ORDERS["distinct"][:8]).epoch(0))
    assert s == 0 and int(b["failures"]) == 1
    assert 1 not in b["row"].tolist()
    np.testing.assert_array_equal(np.asarray(b["raw"]).reshape(-1), b["row"])
    np.testing.assert_array_equal(np.asarray(b["image"])[:, 0, 0, 0], b["row"])


def test_a_standalone_image_lane_still_skips_and_resumes(rows: str) -> None:
    """Without a join, an unreadable image is skipped for the next item and a checkpoint resumes after it."""
    plan = forebay.Plan(forebay.Dataset(rows), global_batch_size=4, order=forebay.Order(ORDERS["distinct"]))
    pipe = forebay.Pipeline(plan).image().transform(forebay.Resize((12, 12))).to_numpy()
    forebay._forebay.inject_failures(io_rows=[1])
    try:
        it = pipe.steps()
        _, b = next(it)
        state = pipe.state_dict()
        _, b1 = next(it)
        it.close()
        again = forebay.Pipeline(plan).image().transform(forebay.Resize((12, 12))).to_numpy()
        again.load_state_dict(state)
        it2 = again.steps()
        _, r1 = next(it2)
        it2.close()
    finally:
        forebay._forebay.inject_failures()
    assert b["row"].tolist() == [4, 5, 6, 7] and int(b["skipped"]) == 1 and state["position"] == 5
    assert r1["row"].tolist() == b1["row"].tolist() and r1["position"].tolist() == b1["position"].tolist()


def test_a_caught_join_error_then_a_new_pipeline_finishes(rows: str) -> None:
    """A step whose every example failed raises (failed_step=RAISE) and shuts its lanes down, and a new pipeline
    opened straight after runs (bounded: a process that hangs fails the test)."""
    code = f"""
        import warnings
        warnings.simplefilter("ignore")
        import forebay
        def pipe(order):
            plan = forebay.Plan(forebay.Dataset({rows!r}), global_batch_size=4, order=forebay.Order(order))
            return (forebay.Pipeline(plan).image().transform(forebay.Resize((12, 12)))
                    .tensor("raw", forebay.DType.INT32, (1,)).to_numpy())
        for _ in range(6):
            forebay._forebay.inject_failures(io_rows=[4, 5, 6])  # (with row 1's truncated tensor: all of step 0)
            try:
                for _ in pipe({ORDERS['distinct']!r}).epoch(0):
                    raise AssertionError("a lost step was delivered")
            except RuntimeError as e:
                assert "every example of step 0 failed" in str(e), e
            finally:
                forebay._forebay.inject_failures()
            assert len(list(pipe({CLEAN!r}).epoch(0))) == 2
        print("ok")
        """
    out = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr[-3000:]


@pytest.fixture(scope="module")
def cameras(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Six one-second videos as two cameras (`media`, `side`); the side camera's file of row 1 is removed after
    indexing, so only that camera fails to read it."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg")
    d = tmp_path_factory.mktemp("cameras")
    media, side = [], []
    for i in range(6):
        for name, out in (("m", media), ("s", side)):
            p = str(d / f"{name}{i}.mp4")
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                            f"testsrc2=duration=1:size=64x48:rate=16,hue=h={60 * i}", "-c:v", "libx264", "-g", "8",
                            "-pix_fmt", "yuv420p", p], check=True)
            out.append(p)
    forebay.index.table(str(d / "ds"), {"media": media, "side": side, "label": list(range(6))},
                        files={"media": forebay.index.File(), "side": forebay.index.File()})
    os.remove(side[1])
    return str(d / "ds")


def test_cameras_that_read_different_clips_raise_before_step_0(cameras: str) -> None:
    plan = forebay.Plan(forebay.Dataset(cameras), global_batch_size=3, order=forebay.Order([0, 1, 2, 3, 4, 5]))
    pipe = forebay.Pipeline(plan).video(frames=2).video(frames=2, column="side").to_numpy()
    it = pipe.epoch(0)
    try:
        with pytest.raises(RuntimeError, match="lanes disagree at step 0"):
            next(it)
    finally:
        it.close()
    assert pipe.state_dict()["step"] == 0 and "position" not in pipe.state_dict()


def test_cameras_without_failures_are_unchanged(cameras: str, tmp_path: Path) -> None:
    plan = forebay.Plan(forebay.Dataset(cameras), global_batch_size=3, order=forebay.Order([0, 2, 3, 4, 5, 0]))
    got = [b["row"].tolist() for _, b in forebay.Pipeline(plan).video(frames=2).video(frames=2, column="side")
           .to_numpy().epoch(0)]
    assert got == [[0, 2, 3], [4, 5, 0]]
