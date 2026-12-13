"""A complete training example is the unit of failure, and joined outputs follow one selection.

An image pipeline's fields, label and metadata come from the image lane's own selection, so slot i of every output
is one example; when an image fails, the whole example is replaced by another example of its batch (pixels, label,
fields, row, position, epoch and draw key together), counted once. The tensor lane replaces a row whose any column
failed the same way, and image + tensor pipelines replace an example any lane lost in every lane. A step whose every
example failed fails with an error instead of delivering zeros. The step count is the same with or without
failures, on every rank, and a checkpoint resumes the same batches."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay import writer
from forebay.options import DType

gpu = pytest.mark.skipif(os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1")
DEVICES = ["cpu", pytest.param("cuda", marks=gpu)]
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")  # (the failures are the point)

ROWS = 24
#: Rows whose image is corrupt (overwritten after indexing).
BAD = (3, 4, 10, 17)


def _hist(i: int) -> list[int]:
    """Row i's list: i % 3 values 2**60 + 10 * i + k."""
    return [2**60 + 10 * i + k for k in range(i % 3)]


def _check_lists(b: dict[str, Any], rows: Any, key: str = "hist") -> None:
    """Assert the list field holds each slot's row's list, end to end, with offsets from 0 and lengths."""
    vals, offs = np.asarray(b[key]), np.asarray(b[forebay.keys.offsets_of(key)])
    lens = np.asarray(b[forebay.keys.length_of(key)])
    rows = np.asarray(rows).reshape(-1)
    assert len(offs) == len(rows) + 1 and offs[0] == 0 and offs[-1] == len(vals)
    for i, r in enumerate(rows.tolist()):
        assert vals[offs[i]:offs[i + 1]].tolist() == _hist(r), f"slot {i}: list of another row than {r}"
        assert lens.reshape(-1)[i] == len(_hist(r))


def _host(v: Any) -> Any:
    if hasattr(v, "detach"):
        return v.detach().cpu().numpy()
    return v


@pytest.fixture(scope="module")
def images(tmp_path_factory: pytest.TempPathFactory) -> str:
    """24 solid PNGs (row i is 10 * i grey), a label (i % 3), an int64 uid (2**53 + i), a list `hist` (`_hist`)
    and a (2, 3) float32 tensor of value i; the images of `BAD` are garbage."""
    d = tmp_path_factory.mktemp("images")
    paths = []
    for i in range(ROWS):
        p = d / f"{i:02d}.png"
        Image.fromarray(np.full((12 + i % 3, 16, 3), 10 * i, np.uint8)).save(p)
        paths.append(str(p))
    forebay.index.table(str(d / "ds"), {"image": paths, "label": [i % 3 for i in range(ROWS)],
                                        "uid": [2**53 + i for i in range(ROWS)],
                                        "hist": [_hist(i) for i in range(ROWS)]},
                        files={"image": forebay.index.File()})
    for i in BAD:
        n = os.path.getsize(paths[i])
        Path(paths[i]).write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * (n // 256 + 1))
    return str(d / "ds")


def _image_pipe(ds: str, device: str, world: int = 1, rank: int = 0, batch: int = 6,
                tuning: forebay.Tuning | None = None, last: forebay.Last = forebay.Last.WRAP) -> forebay.Pipeline:
    plan = forebay.Plan(forebay.Dataset(ds), global_batch_size=batch * world, seed=4, world_size=world, rank=rank,
                        last=last)
    p = (forebay.Pipeline(plan).image().transform(forebay.RandomResizedCrop(8), forebay.HFlip())
         .fields("uid", "hist"))
    return p.to_numpy(tuning=tuning) if device == "cpu" else p.to_torch("cuda:0", tuning=tuning)


def _epoch(pipe: forebay.Pipeline, e: int = 0) -> list[tuple[int, dict[str, Any]]]:
    return [(s, {k: _host(v) for k, v in b.items()}) for s, b in pipe.epoch(e)]


def _steps(pipe: forebay.Pipeline, n: int) -> list[tuple[int, dict[str, Any]]]:
    gen = pipe.steps()
    out = [(s, {k: _host(v) for k, v in b.items()}) for _, (s, b) in zip(range(n), gen)]
    gen.close()  # type: ignore[attr-defined]
    return out


def _check_examples(b: dict[str, Any]) -> int:
    """Assert every slot holds one example (its pixels, label, field and identity agree); its failures."""
    rows = np.asarray(b["row"])
    assert not np.isin(rows, BAD).any(), f"a failed row was delivered: {rows}"
    img = np.asarray(b["image"])
    for i, r in enumerate(rows):
        assert (img[i] == 10 * r).all(), f"slot {i}: pixels of another row than {r}"
    np.testing.assert_array_equal(np.asarray(b["label"]), rows % 3)
    np.testing.assert_array_equal(np.asarray(b["uid"]), 2**53 + rows)
    if "hist" in b:
        _check_lists(b, rows)
    # (a replaced slot repeats its substitute: same position, epoch and draw key)
    pos, draw = np.asarray(b["position"]), np.asarray(b["draw"])
    for p in np.unique(pos):
        assert len(set(draw[pos == p].tolist())) == 1
    return int(b["failures"])


@pytest.mark.parametrize("device", DEVICES)
def test_a_failed_image_is_replaced_with_its_whole_example(images: str, device: str) -> None:
    pipe = _image_pipe(images, device)
    got = _epoch(pipe)
    assert len(got) == pipe.steps_per_epoch(0) == ROWS // 6
    assert sum(_check_examples(b) for _, b in got) == len(BAD)  # (each failed example counted once)
    # Every replaced slot names the example it holds: positions repeat only where a slot was replaced.
    for _, b in got:
        assert len(np.unique(b["position"])) == len(b["position"]) - int(b["failures"])


@pytest.mark.parametrize("device", DEVICES)
def test_replacement_does_not_depend_on_threads_or_lookahead(images: str, device: str) -> None:
    slow = forebay.Tuning(loader=forebay.tuning.Loader(threads=1, lookahead=1))
    a, b = _epoch(_image_pipe(images, device)), _epoch(_image_pipe(images, device, tuning=slow))
    for (sa, x), (sb, y) in zip(a, b, strict=True):
        assert sa == sb
        for k in ("row", "position", "epoch", "draw", "label", "uid", "failures"):
            np.testing.assert_array_equal(np.asarray(x[k]), np.asarray(y[k]), err_msg=k)


@pytest.mark.parametrize("device", DEVICES)
def test_a_checkpoint_after_failures_resumes_the_same_batches_on_two_ranks(images: str, device: str) -> None:
    for rank in range(2):
        straight = _steps(_image_pipe(images, device, 2, rank, batch=3), 6)
        first = _image_pipe(images, device, 2, rank, batch=3)
        gen = first.steps()
        for _ in range(3):
            next(gen)
        state = first.state_dict()
        gen.close()  # type: ignore[attr-defined]
        again = _image_pipe(images, device, 2, rank, batch=3)
        again.load_state_dict(state)
        resumed = _steps(again, 3)
        assert [s for s, _ in resumed] == [s for s, _ in straight[3:]]
        for (_, x), (_, y) in zip(resumed, straight[3:]):
            _check_examples(x)
            for k in ("row", "position", "draw", "uid", "image", "failures"):
                np.testing.assert_array_equal(np.asarray(x[k]), np.asarray(y[k]), err_msg=k)
    # Both ranks deliver the same number of steps, failures or not.
    assert (_image_pipe(images, device, 2, 0, batch=3).steps_per_epoch(0)
            == _image_pipe(images, device, 2, 1, batch=3).steps_per_epoch(0) == len(_epoch(
                _image_pipe(images, device, 2, 1, batch=3))))


def test_the_partial_tail_replaces_from_its_real_examples(images: str) -> None:
    # 24 rows in batches of 7: the last step holds 3 real examples (rows 21..23 in order), padding after them.
    pipe = _image_pipe(images, "cpu", batch=7, last=forebay.Last.PARTIAL)
    got = _epoch(pipe)
    assert sum(_check_examples(b) for _, b in got) == len(BAD)
    assert sum(len(b["row"]) for _, b in got) == ROWS


def test_a_step_whose_every_example_failed_raises(images: str) -> None:
    # Only the bad rows, in batches of two: every example of each step fails, and nothing can replace it.
    plan = forebay.Plan(forebay.Dataset(images), global_batch_size=2, seed=0, rows=list(BAD),
                        shuffle=forebay.Shuffle.NONE)
    pipe = forebay.Pipeline(plan).image().transform(forebay.Resize((8, 8))).to_numpy()
    with pytest.raises(RuntimeError, match="every example of step 0 failed"):
        next(iter(pipe))


@pytest.mark.parametrize("device", DEVICES)
def test_images_and_tensors_replace_an_example_in_every_lane(tmp_path: Path, images: str, device: str) -> None:
    # The same rows with a tensor column; the tensor of row 7 is too long for its column, images of BAD fail.
    paths = sorted(str(p) for p in Path(images).parent.glob("*.png"))
    schema = {"image": writer.Blob(), "label": np.int64, "t": writer.Tensor(DType.FLOAT32, (None, 3))}
    rows = {"image": [Path(p).read_bytes() for p in paths], "label": [i % 3 for i in range(ROWS)],
            "t": [np.full((5 if i == 7 else 2, 3), i, np.float32) for i in range(ROWS)]}
    writer.write(str(tmp_path / "ds"), schema, [rows])
    plan = forebay.Plan(forebay.Dataset(str(tmp_path / "ds")), global_batch_size=6, seed=4)
    p = (forebay.Pipeline(plan).image().transform(forebay.Resize((8, 8)))
         .tensor("t", DType.FLOAT32, (2, 3), ragged=True))
    pipe = p.to_numpy() if device == "cpu" else p.to_torch("cuda:0")
    failures = 0
    for _, b in _epoch(pipe):
        rows_b = np.asarray(b["row"])
        assert not np.isin(rows_b, (*BAD, 7)).any()
        img, t = np.asarray(b["image"]), np.asarray(b["t"])
        for i, r in enumerate(rows_b):
            assert (img[i] == 10 * r).all() and (t[i] == r).all(), (i, r)
        np.testing.assert_array_equal(np.asarray(b["label"]), rows_b % 3)
        failures += int(b["failures"])
    assert failures == len(BAD) + 1


@pytest.fixture(scope="module")
def tensors(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Row i: `a` (2, 3) of i, `b` (n, 2) of i with n = 1 + i % 4 (rows of 4 overflow a column of 3)."""
    d = tmp_path_factory.mktemp("tensors")
    schema = {"a": writer.Tensor(DType.FLOAT32, (2, 3)), "b": writer.Tensor(DType.INT16, (None, 2)),
              "c": writer.Tensor(DType.INT16, (None, 2))}
    rows = {"a": [np.full((2, 3), i, np.float32) for i in range(ROWS)],
            "b": [np.full((1 + i % 4, 2), i, np.int16) for i in range(ROWS)],
            "c": [np.full((1 + i % 4, 2), i, np.int16) for i in range(ROWS)]}
    writer.write(str(d), schema, [rows])
    return str(d)


@pytest.mark.parametrize("device", DEVICES)
def test_a_row_any_of_whose_tensors_failed_is_replaced_whole_and_counted_once(tensors: str, device: str) -> None:
    plan = forebay.Plan(forebay.Dataset(tensors), global_batch_size=8, seed=1)
    p = (forebay.Pipeline(plan).tensor("a", DType.FLOAT32, (2, 3)).tensor("b", DType.INT16, (3, 2), ragged=True)
         .tensor("c", DType.INT16, (3, 2), ragged=True))  # (b and c both fail on the same rows)
    pipe = p.to_numpy() if device == "cpu" else p.to_torch("cuda:0")
    failures = 0
    for _, b in _epoch(pipe):
        rows = np.asarray(b["row"])
        assert not (rows % 4 == 3).any(), rows
        for i, r in enumerate(rows):
            n = 1 + r % 4
            assert (np.asarray(b["a"])[i] == r).all()
            assert (np.asarray(b["b"])[i][:n] == r).all() and not np.asarray(b["b"])[i][n:].any()
            assert int(np.asarray(b["b_len"])[i]) == n
        failures += int(b["failures"])
    assert failures == ROWS // 4  # (one per failed row, though two of its columns failed)


def _subprocess(code: str, timeout: float = 90) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True,
                          timeout=timeout)


@pytest.mark.parametrize("device", DEVICES)
def test_the_smallest_pools_make_progress(images: str, device: str) -> None:
    """One output buffer, one step of look-ahead, one thread and a minimal staging region: the join still makes
    progress, with the consumer holding each batch across the next fetch."""
    tuning = forebay.Tuning(loader=forebay.tuning.Loader(threads=1, lookahead=1, max_batches_out=1),
                            stages=forebay.tuning.Stages(threads=1))
    pipe = _image_pipe(images, device, tuning=tuning)
    got: list[Any] = []
    errors: list[BaseException] = []

    def run() -> None:
        try:
            for step, b in pipe.epoch(0):
                got.append(b)  # (held: every earlier batch stays alive)
        except BaseException as e:
            errors.append(e)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(120)
    assert not t.is_alive(), f"stalled after {len(got)} batches"
    if errors:
        raise errors[0]
    assert len(got) == ROWS // 6
    for b in got:
        _check_examples({k: _host(v) for k, v in b.items()})


def test_cancelling_mid_epoch_then_continuing_delivers_the_straight_batches(images: str) -> None:
    pipe = _image_pipe(images, "cpu")
    straight = _epoch(pipe, 1)
    gen = pipe.epoch(0)
    next(gen)  # (the lane has later steps in flight)
    gen.close()  # type: ignore[attr-defined]
    again = _epoch(pipe, 1)
    for (sa, a), (sb, b) in zip(straight, again, strict=True):
        assert sa == sb
        np.testing.assert_array_equal(a["image"], b["image"])
        np.testing.assert_array_equal(a["uid"], b["uid"])


def test_a_dropped_pipeline_with_work_in_flight_exits(images: str) -> None:
    r = _subprocess(f"""
        import forebay
        plan = forebay.Plan(forebay.Dataset({images!r}), global_batch_size=6, seed=4)
        pipe = forebay.Pipeline(plan).image().transform(forebay.Resize((8, 8))).fields("uid").to_numpy()
        gen = pipe.steps()
        next(gen)
        print("ok")
    """)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr


@pytest.fixture(scope="module")
def blocks(tmp_path_factory: pytest.TempPathFactory) -> str:
    """32 rows of a 2 MiB float32 tensor, for window plans."""
    d = tmp_path_factory.mktemp("blocks")
    writer.write(str(d), {"t": writer.Tensor(DType.FLOAT32, (512, 1024))},
                 [{"t": [np.full((512, 1024), i, np.float32) for i in range(32)]}])
    return str(d)


@pytest.mark.parametrize(("arena_mb", "fits"), [(56, True), (55, False), (1, False)])
def test_a_window_plan_rejects_an_arena_below_its_working_set(blocks: str, arena_mb: int, fits: bool) -> None:
    """A window plan keeps the window its batches come from resident while the next windows are read: 4 x (8 + 4)
    + 2 x 4 = 56 MiB here. A smaller read arena is refused when the pipeline opens, before anything is read; at
    56 MiB the pipeline makes progress."""
    r = _subprocess(f"""
        import forebay
        plan = forebay.Plan(forebay.Dataset({blocks!r}), global_batch_size=4, seed=0,
                            window=forebay.StorageWindow(pool_mb=8, block_mb=4))
        tuning = forebay.Tuning(io=forebay.tuning.IO(read_arena_mb={arena_mb}))
        pipe = forebay.Pipeline(plan).tensor("t", forebay.DType.FLOAT32, (512, 1024)).to_numpy(tuning=tuning)
        try:
            print(len(list(pipe.epoch(0))), "steps")
        except RuntimeError as e:
            print("refused:", e)
    """, timeout=60)
    assert r.returncode == 0, r.stderr
    if fits:
        assert "8 steps" in r.stdout, r.stdout
    else:
        assert "refused:" in r.stdout and "read_arena_mb" in r.stdout and "at least 56" in r.stdout, r.stdout


def test_a_clip_with_a_failed_frame_is_replaced_whole(images: str) -> None:
    """A clip is one example: a clip that shows a failed frame takes another clip of its batch, every frame, with
    its rows, unit, crops, position, draw key and fields."""
    # Units of 4 rows; the units at 0 and 7 show a bad row (3; 10), the others none.
    units = forebay.ClipUnits(first=[0, 5, 7, 11, 18, 20], rows=[4] * 6, box=[(0, 0, 16, 12)] * 6)
    plan = forebay.Plan(forebay.Dataset(images), global_batch_size=3, seed=1)
    pipe = (forebay.Pipeline(plan).image(clips=forebay.Clips(4, units)).transform(forebay.Resize((8, 8)))
            .fields("uid", "hist").to_numpy())
    got = _epoch(pipe)
    assert len(got) == pipe.steps_per_epoch(0) == 2
    failures = 0
    for _, b in got:
        rows = np.asarray(b["row"])
        assert rows.shape == (3, 4)
        for c in range(3):
            assert not np.isin(rows[c], BAD).any(), f"a clip with a failed frame was delivered: {rows[c]}"
            assert rows[c].tolist() == list(range(rows[c][0], rows[c][0] + 4))  # (one clip's frames)
            assert units.first.index(int(rows[c][0])) == int(b["unit"][c])
            for f in range(4):
                assert (b["image"][c, f] == 10 * rows[c, f]).all()
        np.testing.assert_array_equal(np.asarray(b["uid"]), 2**53 + rows)
        np.testing.assert_array_equal(np.asarray(b["label"]), rows[:, 0] % 3)
        _check_lists(b, rows)
        # (one position, epoch and draw key per clip: a replaced clip repeats its substitute's)
        assert b["position"].shape == b["draw"].shape == b["epoch"].shape == (3,)
        for c in range(3):
            same = b["unit"] == b["unit"][c]
            assert (b["position"][same] == b["position"][c]).all() and (b["draw"][same] == b["draw"][c]).all()
        failures += int(b["failures"])
    assert failures == 2  # (two clips failed, each counted once)


@pytest.fixture(scope="module")
def videos(tmp_path_factory: pytest.TempPathFactory) -> str:
    """6 one-second videos with audio (row i: a test pattern, a tone of 200 * (i + 1) Hz), a label i, an int64 uid
    (2**53 + i) and a list `hist` (`_hist`); two video columns (cameras) of the same files."""
    import shutil

    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg")
    d = tmp_path_factory.mktemp("videos")
    paths = []
    for i in range(6):
        p = str(d / f"{i}.mp4")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                        f"testsrc2=duration=1:size=64x48:rate=16,hue=h={60 * i}", "-f", "lavfi", "-i",
                        f"sine=frequency={200 * (i + 1)}:sample_rate=16000:duration=1", "-c:v", "libx264", "-g",
                        "8", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", p], check=True)
        paths.append(p)
    forebay.index.table(str(d / "ds"), {"media": paths, "side": list(paths), "label": list(range(6)),
                                        "uid": [2**53 + i for i in range(6)], "hist": [_hist(i) for i in range(6)]},
                        files={"media": forebay.index.File(), "side": forebay.index.File()})
    return str(d / "ds")


def _video_steps(ds: str, device: str, fail: list[int], cameras: bool = False) -> list[tuple[int, dict[str, Any]]]:
    plan = forebay.Plan(forebay.Dataset(ds), global_batch_size=3, seed=3)
    p = forebay.Pipeline(plan).video(frames=2)
    p = (p.video(frames=2, column="side") if cameras else p.audio(rate=8000, seconds=0.25))
    p = p.fields("uid", "hist")
    pipe = p.to_numpy() if device == "cpu" else p.to_torch("cuda:0")
    forebay._forebay.inject_failures(decode_rows=fail)
    try:
        return _epoch(pipe)
    finally:
        forebay._forebay.inject_failures()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cameras", [False, True])
def test_a_failed_clip_is_replaced_with_its_whole_example(videos: str, device: str, cameras: bool) -> None:
    """A video clip that fails to decode is replaced, whole, by another clip of its batch: every output of the slot
    (frames, audio, label, row, unit, position, epoch, draw key, start, frame numbers, fields) is the substitute's,
    exactly as a run without the failure delivers the substitute, and the failure counts once."""
    clean = _video_steps(videos, device, [])
    failed = _video_steps(videos, device, [1])
    assert len(clean) == len(failed) == 2
    total = 0
    for (s0, a), (s1, b) in zip(clean, failed):
        assert s0 == s1
        src = list(range(3))
        for slot, j in b["replaced"]:
            src[slot] = j
        assert (1 in a["row"].tolist()) == (src != list(range(3)))
        assert 1 not in b["row"].tolist()
        idx = np.asarray(src)
        for k in ("video", "audio", "label", "row", "unit", "position", "epoch", "draw", "start", "frame", "uid",
                  "media", "side"):
            if k in a:
                np.testing.assert_array_equal(np.asarray(b[k]), np.asarray(a[k])[idx], err_msg=k)
        _check_lists(b, b["row"])
        total += int(b["failures"])
    assert total == 1
