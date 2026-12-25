"""Plan(order=): each epoch's units given explicitly (fb.Order, Order.from_keys, fb.row_keys), and
Clips(at=fb.Grid()): every frame of every video once, in order (with Last.PARTIAL). CPU lanes
always; the video and GPU tests with FOREBAY_GPU_TESTS=1 (the video ones also need ffmpeg)."""

import os
import shutil
import subprocess

import numpy as np
import pytest

import forebay as fb
from forebay import _forebay

pytestmark = pytest.mark.skipif(not hasattr(_forebay, "ImageLane"), reason="needs forebay's engine")
gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1" or not _forebay.HAS_CUDA,
    reason="needs FOREBAY_GPU_TESTS=1 and an NVIDIA platform (not macOS)",
)
ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")

N, B = 40, 8


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    from PIL import Image

    tmp = tmp_path_factory.mktemp("order")
    for c in ("easy", "hard"):
        d = tmp / "img" / c
        d.mkdir(parents=True)
        for i in range(N // 2):
            Image.fromarray(np.full((40, 40, 3), i * 6, np.uint8)).save(
                d / f"{i:03d}.jpg", quality=95
            )
    out = str(tmp / "ds")
    os.makedirs(out)
    fb.index.files(out, str(tmp / "img" / "**" / "*.jpg"), fields_from_path=fb.index.PARENT)
    return out


def _rows(p, epochs=1):
    end = p.plan.epoch_bounds(epochs - 1)[1]
    out = []
    it = p.steps()
    for step, b in it:
        out.append(([int(r) for r in b["row"]], list(b["epoch"])))
        if step + 1 == end:
            break
    it.close()
    return out


def _pipe(root, order, **kw):
    return fb.Pipeline(
        fb.Plan(fb.Dataset(root), global_batch_size=B, seed=3, order=order, **kw), fb.Image()
    ).transform(fb.RandomResizedCrop(32), fb.HFlip())


def test_fixed_order_is_delivered_as_given(root):
    # Reversed, then row 5 three more times.
    seq = list(range(N - 1, -1, -1)) + [5, 5, 5]
    got = _rows(_pipe(root, fb.Order(seq), last=fb.Last.PARTIAL), 2)
    rows = [r for g in got for r in g[0]]
    assert rows == seq + seq
    assert len(got) == 2 * 6 and len(got[5][0]) == 3


def test_function_order_curriculum(root):
    def curriculum(epoch, rng, attrs):
        hard = attrs["class"] == attrs.names["class"].index("hard")
        rows = np.flatnonzero(~hard) if epoch == 0 else np.arange(attrs.rows)
        return rng.permutation(rows)

    p = _pipe(root, fb.Order(curriculum), last=fb.Last.PARTIAL)
    assert p.plan.steps(0) == 3 and p.plan.steps(1) == 5
    got = _rows(p, 2)
    e0 = [r for g in got if g[1][0] == 0 for r in g[0]]
    e1 = [r for g in got if g[1][0] == 1 for r in g[0]]
    assert sorted(e0) == list(range(N // 2)) and sorted(e1) == list(range(N))
    # Deterministic (rng from (seed, epoch)) and the same on every rank.
    assert _rows(p, 2) == got
    halves = [
        _rows(_pipe(root, fb.Order(curriculum), last=fb.Last.PARTIAL, world_size=2, rank=r), 2)
        for r in range(2)
    ]
    assert [a[0] + b[0] for a, b in zip(*halves)] == [g[0] for g in got]
    # The plan's view shows the same plan.
    v = p.plan.view(8)
    assert v.samples["row"].tolist() == [r for g in got for r in g[0]]


def test_from_keys_and_row_keys(root):
    keys = fb.row_keys(fb.Dataset(root))
    assert len(keys) == N and keys[0].endswith(os.path.join("easy", "000.jpg"))
    want = [keys[i] for i in (7, 3, 30, 3)]
    got = _rows(_pipe(root, fb.Order.from_keys(want * 2)), 1)
    assert got[0][0] == [7, 3, 30, 3] * 2
    with pytest.raises(KeyError, match="name no row"):
        next(_pipe(root, fb.Order.from_keys(["nope.jpg"] * 8)).steps())


def test_order_errors(root):
    with pytest.raises(ValueError, match="has unit 40"):
        next(_pipe(root, fb.Order([0, 40])).steps())
    with pytest.raises(ValueError, match="non-empty"):
        next(_pipe(root, fb.Order([])).steps())

    # A later epoch failing is raised on the consumer's thread, not inside a lane.
    def bad(epoch, rng, attrs):
        if epoch == 1:
            raise RuntimeError("epoch 1 failed")
        return np.arange(N)

    with pytest.raises(RuntimeError, match="epoch 1 failed"):
        for _ in _pipe(root, fb.Order(bad)).steps():
            pass
    ds = fb.Dataset(root)
    for kw in (
        {"weights": [1.0] * N},
        {"where": "label == 0"},
        {"shuffle": fb.Shuffle.NONE},
        {"epoch_size": 8},
        {"shuffle": fb.StorageWindow()},
    ):
        with pytest.raises(ValueError, match="do not apply"):
            fb.Plan(ds, order=fb.Order([0]), **kw)
    with pytest.raises(ValueError, match="within="):
        fb.Plan(ds, order=fb.Order([0]), units=fb.Clips(tile=fb.Tile(2.0)))


def test_python_lane_follows_the_order(root):
    p = fb.Pipeline(
        fb.Plan(fb.Dataset(root), global_batch_size=B, order=fb.Order(list(range(0, N, 2)))),
        fb.Python(lambda s: {"r": s["row"]}),
    ).tuned(fb.Tuning(python=fb.tuning.Python(threads=2)))
    it = p.steps()
    _, b = next(it)
    it.close()
    assert [int(r) for r in b["r"]] == list(range(0, 16, 2))


# --- video: Clips(at=fb.Grid()), and an order over its units


@pytest.fixture(scope="module")
def vroot(tmp_path_factory):

    tmp = tmp_path_factory.mktemp("vorder")
    (tmp / "v").mkdir()
    # Moving test patterns (neighbouring frames differ), at 25 fps and NTSC 29.97 fps.
    for i, (n, rate) in enumerate(((50, "25"), (37, "30000/1001"), (64, "30000/1001"))):
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=size=96x64:rate={rate}",
                "-frames:v",
                str(n),
                "-c:v",
                "libx264",
                "-g",
                "16",
                "-pix_fmt",
                "yuv420p",
                str(tmp / "v" / f"{i}.mp4"),
            ],
            check=True,
        )
    out = str(tmp / "vds")
    os.makedirs(out)
    fb.index.files(out, str(tmp / "v" / "*.mp4"), column="media")
    return out


def _decoded(path):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return (
        np.frombuffer(raw, np.uint8).reshape(-1, 64, 96, 3).transpose(0, 3, 1, 2).astype(np.float32)
    )


@gpu
@ffmpeg
@pytest.mark.parametrize("T", [16, 7])
def test_chunks_deliver_every_frame_once(vroot, T):
    ds = fb.Dataset(vroot)
    plan = fb.Plan(
        ds,
        global_batch_size=3,
        units=fb.Clips(frames=T, at=fb.Grid()),
        shuffle=fb.Shuffle.NONE,
        last=fb.Last.PARTIAL,
    )
    p = (
        fb.Pipeline(plan, fb.Video())
        .transform(fb.Resize((64, 96)))
        .to_numpy(0, tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2)))
    )
    frames: dict[int, list[int]] = {}
    pixels = {}
    for _, b in p.epoch(0):
        for r, fr, v in zip(b["row"], b["frame"], b["video"]):
            for f, img in zip(fr, v):
                if f >= 0:
                    frames.setdefault(int(r), []).append(int(f))
                    pixels[(int(r), int(f))] = img.astype(np.float32)
    keys = fb.row_keys(ds)
    for r, k in enumerate(keys):
        ref = _decoded(k)
        # Every frame once, in order.
        assert frames[r] == list(range(len(ref))), k
        # And frame f is the source's frame f.
        for f in range(1, len(ref) - 1):
            d = [np.abs(pixels[(r, f)] - ref[j]).mean() for j in (f - 1, f, f + 1)]
            assert int(np.argmin(d)) == 1, (k, f, d)


@gpu
@ffmpeg
def test_order_over_unit_table(vroot):
    ds = fb.Dataset(vroot)
    # The last video's chunks first, then the rest: units ordered by their video, descending.
    order = fb.Order(lambda epoch, rng, attrs: np.argsort(-attrs.row, kind="stable"))
    plan = fb.Plan(
        ds,
        global_batch_size=2,
        units=fb.Clips(frames=16, at=fb.Grid()),
        order=order,
        last=fb.Last.PARTIAL,
    )
    p = (
        fb.Pipeline(plan, fb.Video())
        .transform(fb.Resize((64, 96)))
        .to_numpy(0, tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2)))
    )
    rows = [int(r) for _, b in p.epoch(0) for r in b["row"]]
    # 4, 3 and 4 chunks of 50, 37, 64 frames.
    assert rows == [2] * 4 + [1] * 3 + [0] * 4


@ffmpeg
def test_chunks_table(vroot):
    plan = fb.Plan(
        fb.Dataset(vroot),
        global_batch_size=1,
        units=fb.Clips(frames=16, at=fb.Grid()),
        shuffle=fb.Shuffle.NONE,
        last=fb.Last.PARTIAL,
    )
    assert plan.samples(0) == 11
    u = plan.view(steps=11).samples
    # 50, 37, 64 frames.
    assert list(u["row"]) == [0] * 4 + [1] * 3 + [2] * 4
    assert (
        u["lo"][0] == 0.0
        and abs(u["lo"][1] - 15.5 / 25) < 1e-9
        and abs(u["hi"][3] - 50 / 25) < 1e-9
    )
    with pytest.raises(ValueError, match="at least 1"):
        fb.Clips(frames=0, at=fb.Grid())
