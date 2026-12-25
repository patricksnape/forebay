"""Plan(last=): an epoch's last step under WRAP, DROP and PARTIAL.

WRAP carries on into the next epoch, DROP skips it and PARTIAL makes a smaller last batch (every
item exactly once). Batches carry their items' epoch. CPU lanes always; the GPU lane with
FOREBAY_GPU_TESTS=1."""

import os
from dataclasses import replace

import numpy as np
import pytest

import forebay as fb
from forebay import _forebay

pytestmark = pytest.mark.skipif(not hasattr(_forebay, "ImageLane"), reason="needs forebay's engine")
gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1" or not _forebay.HAS_CUDA,
    reason="needs FOREBAY_GPU_TESTS=1 and an NVIDIA platform (not macOS)",
)

N, B = 61, 8


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    from PIL import Image

    tmp = tmp_path_factory.mktemp("last")
    d = tmp / "img" / "a"
    d.mkdir(parents=True)
    for i in range(N):
        a = np.full((40, 52, 3), i * 4 % 256, np.uint8)
        Image.fromarray(a).save(d / f"{i:03d}.jpg", quality=95)
    out = str(tmp / "ds")
    os.makedirs(out)
    fb.index.files(out, str(tmp / "img" / "**" / "*.jpg"), fields_from_path=fb.index.PARENT)
    return out


def _pipe(root, last, shuffle=fb.Shuffle.GLOBAL, world_size=1, rank=0, batch=B, **kw):
    plan = fb.Plan(
        fb.Dataset(root),
        global_batch_size=batch,
        seed=5,
        shuffle=shuffle,
        last=last,
        world_size=world_size,
        rank=rank,
        **kw,
    )
    return fb.Pipeline(plan, fb.Image(), fb.Fields("label")).transform(
        fb.Resize(32), fb.CenterCrop(32)
    )


def _epoch(p, epochs=1):
    """Every batch of the first `epochs` epochs: [(step, rows, epochs, image shape)]."""
    end = p.plan.epoch_bounds(epochs - 1)[1]
    out = []
    it = p.steps()
    for step, b in it:
        out.append((step, [int(r) for r in b["row"]], list(b["epoch"]), tuple(b["image"].shape)))
        if step + 1 == end:
            break
    it.close()
    return out


@pytest.mark.parametrize("dev", [None, pytest.param(0, marks=gpu)])
def test_partial_is_every_item_once(root, dev):
    p = _pipe(root, fb.Last.PARTIAL)
    if dev is not None:
        p = p.to_numpy(dev, tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2)))
    assert (
        p.plan.epoch_bounds(0) == (0, 8)
        and p.plan.epoch_bounds(1) == (8, 16)
        and p.plan.steps(0) == 8
    )
    got = _epoch(p, 2)
    for e in (0, 1):
        steps = [g for g in got if g[0] in range(8 * e, 8 * e + 8)]
        rows = [r for g in steps for r in g[1]]
        assert sorted(rows) == list(range(N)), e
        assert all(ep == e for g in steps for ep in g[2])
        assert [g[3][0] for g in steps] == [8] * 7 + [5]
    assert got[7][3] == (5, 3, 32, 32)


@pytest.mark.parametrize("dev", [None, pytest.param(0, marks=gpu)])
def test_drop_skips_the_partial_step(root, dev):
    p = _pipe(root, fb.Last.DROP, shuffle=fb.Shuffle.NONE)
    if dev is not None:
        p = p.to_numpy(dev, tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2)))
    assert p.plan.epoch_bounds(1) == (7, 14)
    got = _epoch(p, 2)
    assert [g[0] for g in got] == list(range(14))
    assert all(g[3][0] == 8 for g in got)
    # Storage order: rows 56..60 sit out.
    assert [r for g in got[:7] for r in g[1]] == list(range(56))
    assert [r for g in got[7:] for r in g[1]] == list(range(56))
    assert [set(g[2]) for g in got] == [{0}] * 7 + [{1}] * 7


def test_wrap_carries_on_and_reports_epochs(root):
    got = _epoch(_pipe(root, fb.Last.WRAP, shuffle=fb.Shuffle.NONE), 1)
    assert len(got) == 8 and all(g[3][0] == 8 for g in got)
    assert got[7][1] == [56, 57, 58, 59, 60, 0, 1, 2]
    assert got[7][2] == [0] * 5 + [1] * 3


def test_partial_data_parallel_shares(root):
    """Real items are a prefix of the global step: rank shares of the last 5 items, 4 ranks of 2."""
    sizes = []
    for r in range(4):
        got = _epoch(_pipe(root, fb.Last.PARTIAL, world_size=4, rank=r), 1)
        sizes.append([g[3][0] for g in got])
    assert [s[-1] for s in sizes] == [2, 2, 1, 0]
    assert all(s[:-1] == [2] * 7 for s in sizes)


def test_partial_torch_cpu(root):
    torch = pytest.importorskip("torch")
    got = []
    it = (
        _pipe(root, fb.Last.PARTIAL)
        .to_torch("cpu", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2)))
        .steps()
    )
    for step, b in it:
        got.append(b)
        if step == 7:
            break
    it.close()
    assert isinstance(got[-1]["image"], torch.Tensor) and got[-1]["image"].shape[0] == 5
    assert got[-1]["label"].shape[0] == 5 and len(got[-1]["row"]) == 5


def test_last_validation(root):
    with pytest.raises(TypeError, match="Last"):
        fb.Plan(fb.Dataset(root), last="partial")
    with pytest.raises(ValueError, match="whole batch"):
        next(_pipe(root, fb.Last.DROP, batch=64).steps())


def test_plan_arguments_checked(root):
    ds = fb.Dataset(root)
    for size, r in ((2, 2), (2, -1), (0, 0)):
        with pytest.raises(ValueError, match="rank"):
            fb.Plan(ds, world_size=size, rank=r)
    with pytest.raises(ValueError, match="batch"):
        fb.Plan(ds, global_batch_size=0)
    with pytest.raises(ValueError, match="epoch_size"):
        fb.Plan(ds, epoch_size=0)


def test_epoch_size_without_weights(root):
    """epoch_size= alone sets the epoch's uses (each row equally often)."""
    p = _pipe(root, fb.Last.WRAP, epoch_size=24)
    assert p.plan.steps(0) == 3
    p = _pipe(root, fb.Last.WRAP, epoch_size=24, weights=[1.0] * 30 + [0.0] * 31)
    rows = [r for g in _epoch(p, 1) for r in g[1]]
    assert len(rows) == 24 and max(rows) < 30


def test_partial_python_lane(root):
    """The Python lane follows the same plan: every row once, the last batch smaller."""
    p = fb.Pipeline(
        fb.Plan(fb.Dataset(root), global_batch_size=B, seed=5, last=fb.Last.PARTIAL),
        fb.Python(lambda s: {"row2": s["row"] * 2}),
    ).tuned(fb.Tuning(python=fb.tuning.Python(threads=2)))
    rows, sizes = [], []
    it = p.steps()
    for step, b in it:
        rows += [int(r) for r in b["row"]]
        sizes.append(len(b["row"]))
        assert len(b["row2"]) == len(b["row"]) and set(b["epoch"]) == {0}
        if step == 7:
            break
    it.close()
    assert sorted(rows) == list(range(N)) and sizes == [8] * 7 + [5]


def test_window_plan_partial_and_drop(root):
    for last, steps, tail in ((fb.Last.PARTIAL, 8, 5), (fb.Last.DROP, 7, 8)):
        p = _pipe(root, last, shuffle=fb.StorageWindow(reuse=1, pool_mb=8, block_mb=1))
        assert p.plan.steps(0) == steps
        got = _epoch(p, 1)
        assert len(got) == steps and got[-1][3][0] == tail
        rows = [r for g in got for r in g[1]]
        assert len(set(rows)) == len(rows) == N - (N % B if last is fb.Last.DROP else 0)


def test_plan_view_shows_partial_batches(root):
    v = _pipe(root, fb.Last.PARTIAL).plan.view(16)
    per_step = np.bincount(v.samples["step"])
    assert per_step.tolist() == [8] * 7 + [5] + [8] * 7 + [5]
    assert sorted(v.samples["row"][v.samples["epoch"] == 0].tolist()) == list(range(N))
    d = _pipe(root, fb.Last.DROP).plan.view(14)
    assert np.bincount(d.samples["step"]).tolist() == [8] * 14


def test_python_draw_is_per_use_whatever_the_threads(root):
    """`sample["draw"]` is the same per use for any thread count, and differs per use."""

    def draws(threads):
        p = fb.Pipeline(
            fb.Plan(fb.Dataset(root), global_batch_size=B, seed=5),
            fb.Python(lambda s: {"u": fb.random.uniform(s["draw"], 300, 0), "d": s["draw"]}),
        ).tuned(fb.Tuning(python=fb.tuning.Python(threads=threads)))
        out = {}
        it = p.steps()
        for step, b in it:
            # The batch carries the keys too.
            assert np.array_equal(b["draw"], b["d"])
            for pos, d, u in zip(b["position"], b["d"], b["u"]):
                out[int(pos)] = (int(d), float(u))
            if step == 3:
                break
        it.close()
        return out

    one, many = draws(1), draws(4)
    assert one == many and len(set(one.values())) == len(one)


def test_python_draw_is_the_key_a_lane_gives_the_use(root):
    """A `.python` sample's `draw` is the `batch["draw"]` the image lane gives the same use.

    That is for the same plan; another plan seed gives other keys."""

    def keys(pipe_of):
        out = {}
        it = pipe_of(fb.Plan(fb.Dataset(root), global_batch_size=B, seed=5)).steps()
        for step, b in it:
            out.update(zip(b["position"].tolist(), b["draw"].tolist()))
            if step == 3:
                break
        it.close()
        return out

    py = keys(lambda plan: fb.Pipeline(plan, fb.Python(lambda s: {"d": s["draw"]})))
    lane = keys(
        lambda plan: fb.Pipeline(plan, fb.Image()).transform(fb.Resize(32), fb.CenterCrop(32))
    )
    assert py == lane and len(set(py.values())) == len(py)
    other = keys(
        lambda plan: fb.Pipeline(replace(plan, seed=6), fb.Image()).transform(
            fb.Resize(32), fb.CenterCrop(32)
        )
    )
    assert other.keys() == lane.keys() and all(other[p] != lane[p] for p in lane)
