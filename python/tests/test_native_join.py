"""Images beside a tensor are one native join: one plan's groups, failures settled once across both
lanes.

Every row r holds an image of grey level r and a tensor of value r, so slot i of a batch is one
example exactly when its pixels, tensor, label and row agree. Rows in BAD fail: their image read
(injected) or their tensor (truncated).
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay

gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
)
DEVICES = ["cpu", pytest.param("cuda", marks=gpu)]
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")

ROWS = 30
#: Rows whose image read fails, and rows whose tensor is truncated.
BAD_IMAGE, BAD_TENSOR = (3, 11, 20), (7, 11, 26)


@pytest.fixture(scope="module")
def rows(tmp_path_factory: pytest.TempPathFactory) -> str:
    root = tmp_path_factory.mktemp("native-join")
    table: dict[str, list[Any]] = {"image": [], "raw": [], "label": []}
    for r in range(ROWS):
        image, raw = root / f"{r}.png", root / f"{r}.raw"
        Image.new("RGB", (12, 12), (r, r, r)).save(image)
        raw.write_bytes(b"?" if r in BAD_TENSOR else np.array([r], "<i4").tobytes())
        table["image"].append(str(image))
        table["raw"].append(str(raw))
        table["label"].append(r)
    forebay.index.table(
        str(root / "ds"),
        table,
        file_columns={"image": forebay.index.File(), "raw": forebay.index.File()},
    )
    return str(root / "ds")


def _pipe(
    ds: str,
    device: str,
    world: int = 1,
    rank: int = 0,
    batch: int = 6,
    last: forebay.Last = forebay.Last.WRAP,
    on_failure: forebay.OnFailure | None = None,
) -> forebay.Pipeline:
    plan = forebay.Plan(
        forebay.Dataset(ds), global_batch_size=batch, seed=3, world_size=world, rank=rank, last=last
    )
    p = forebay.Pipeline(
        plan,
        forebay.Image(),
        forebay.Tensor("raw", dtype=forebay.DType.INT32, shape=(1,)),
        forebay.Fields("label"),
    ).transform(forebay.Resize((12, 12)))
    return (
        p.to_numpy(on_failure=on_failure)
        if device == "cpu"
        else p.to_torch("cuda:0", on_failure=on_failure)
    )


def _host(v: Any) -> np.ndarray:
    return np.asarray(v.cpu() if hasattr(v, "cpu") else v)


def _copy(b: dict[str, Any]) -> dict[str, np.ndarray]:
    return {k: _host(b[k]).copy() for k in ("image", "raw", "label", "row", "position")}


def _check(b: dict[str, Any]) -> None:
    """One identity per slot across every output, and no failed row delivered."""
    rows = _host(b["row"])
    np.testing.assert_array_equal(_host(b["image"])[:, 0, 0, 0], rows)
    np.testing.assert_array_equal(_host(b["raw"]).reshape(-1), rows)
    np.testing.assert_array_equal(_host(b["label"]), rows)
    assert not set(rows.tolist()) & set(BAD_IMAGE + BAD_TENSOR)


def _run(pipe: forebay.Pipeline, epochs: int = 2) -> list[tuple[int, dict[str, np.ndarray], int]]:
    forebay._forebay.inject_failures(io_rows=list(BAD_IMAGE))
    try:
        out = []
        for e in range(epochs):
            for s, b in pipe.epoch(e):
                _check(b)
                out.append((s, _copy(b), int(b["failures"])))
        return out
    finally:
        forebay._forebay.inject_failures()


def _bad_uses(pipe: forebay.Pipeline, epochs: int) -> int:
    return sum(len(pipe.positions_of(r, epochs=range(epochs))) for r in set(BAD_IMAGE + BAD_TENSOR))


@pytest.mark.parametrize("device", DEVICES)
def test_every_slot_is_one_example_and_each_failure_counts_once(rows: str, device: str) -> None:
    """Row 11 fails in both lanes: it counts once. The steps and positions are the plan's, failures
    or not."""
    pipe = _pipe(rows, device)
    got = _run(pipe)
    assert sum(f for _, _, f in got) == _bad_uses(pipe, 2)
    assert [s for s, _, _ in got] == list(range(len(got))) == list(range(2 * pipe.plan.steps(0)))
    # A replacement comes from its own step.
    for s, b, _ in got:
        assert all(p // 6 == s for p in b["position"].tolist()), (s, b["position"])


@pytest.mark.parametrize("device", DEVICES)
def test_a_failed_example_is_zeroed_in_every_engine(rows: str, device: str) -> None:
    pipe = _pipe(rows, device, on_failure=forebay.OnFailure.ZERO)
    seen = 0
    for _, b in pipe.epoch(0):
        valid = _host(b["valid"])
        for v, r, raw, img in zip(valid, b["row"], _host(b["raw"]), _host(b["image"])):
            assert v == (r not in BAD_TENSOR)
            assert (raw == (r if v else 0)).all() and (img == (r if v else 0)).all()
            seen += not v
    assert seen == len(BAD_TENSOR)


@pytest.mark.parametrize("device", DEVICES)
def test_a_held_batch_keeps_its_contents_while_later_batches_arrive(rows: str, device: str) -> None:
    forebay._forebay.inject_failures(io_rows=list(BAD_IMAGE))
    try:
        it = _pipe(rows, device).steps()
        # The batches themselves, still the lanes' buffers.
        held = [next(it)[1] for _ in range(2)]
        snap = [_copy(b) for b in held]
        for _ in range(12):
            _check(next(it)[1])
        it.close()
    finally:
        forebay._forebay.inject_failures()
    for b, s in zip(held, snap):
        for k, v in s.items():
            np.testing.assert_array_equal(_host(b[k]), v)


@pytest.mark.parametrize("device", DEVICES)
def test_a_checkpoint_replays_the_same_batches(rows: str, device: str) -> None:
    straight = _run(_pipe(rows, device))
    pipe = _pipe(rows, device)
    forebay._forebay.inject_failures(io_rows=list(BAD_IMAGE))
    try:
        it = pipe.steps()
        for _ in range(4):
            next(it)
        state = pipe.state_dict()
        # Cancelled with work in flight.
        it.close()
        again = _pipe(rows, device)
        again.load_state_dict(state)
        it2 = again.steps()
        replay = [next(it2) for _ in range(6)]
        it2.close()
    finally:
        forebay._forebay.inject_failures()
    assert state["step"] == 4
    for (s, b), (s0, b0, _) in zip(replay, straight[4:10]):
        assert s == s0
        for k, v in b0.items():
            np.testing.assert_array_equal(_host(b[k]), v)


def test_a_cancelled_loop_reopens_on_the_same_pipeline(rows: str) -> None:
    pipe = _pipe(rows, "cpu")
    forebay._forebay.inject_failures(io_rows=list(BAD_IMAGE))
    try:
        it = pipe.epoch(0)
        next(it)
        it.close()
        again = [(s, _copy(b)) for s, b in pipe.epoch(0)]
    finally:
        forebay._forebay.inject_failures()
    fresh = _run(_pipe(rows, "cpu"), epochs=1)
    assert [s for s, _ in again] == [s for s, _, _ in fresh]
    for (_, b), (_, b0, _) in zip(again, fresh):
        np.testing.assert_array_equal(b["row"], b0["row"])


def test_an_empty_rank_advances_with_the_others(rows: str) -> None:
    """Thirty rows in global batches of 12 on two ranks: the last step holds 6 real examples, all on
    rank 0, so rank 1's last batch is empty; both ranks deliver the same steps, and every real slot
    is delivered once."""
    got = [
        _run(_pipe(rows, "cpu", world=2, rank=r, batch=12, last=forebay.Last.PARTIAL), epochs=1)
        for r in (0, 1)
    ]
    assert [s for s, _, _ in got[0]] == [s for s, _, _ in got[1]]
    assert len(got[1][-1][1]["row"]) == 0
    seen = sorted(p for g in got for _, b, _ in g for p in b["position"].tolist())
    bad = sum(f for g in got for _, _, f in g)
    assert len(seen) == ROWS and bad == len(set(BAD_IMAGE + BAD_TENSOR))


def test_a_closed_lane_frees_its_engine_and_refuses_calls(rows: str) -> None:
    """`close()` frees each lane's engine at once (not when a reference cycle is collected): later
    calls raise."""
    pipe = _pipe(rows, "cpu")
    lanes: list[Any] = []
    feed = forebay._forebay.JoinFeed(2)
    (iname, isub), (tname, tsub) = pipe._lane_subs()
    ilane, _ = isub._image_lane(lanes, feed=feed)
    tlane, _ = tsub._tensor_lane(lanes, feed=feed)
    join = forebay._forebay.Join([ilane, tlane], [iname, tname])
    assert join.next()[0] == 0
    for lane, kind in ((ilane, "image"), (tlane, "tensor")):
        lane.close()
        # A second close does nothing.
        lane.close()
        with pytest.raises(RuntimeError, match=f"the {kind} engine is closed"):
            lane.next()
        with pytest.raises(RuntimeError, match=f"the {kind} engine is closed"):
            lane.step()
    with pytest.raises(RuntimeError, match="engine is closed"):
        join.next()
