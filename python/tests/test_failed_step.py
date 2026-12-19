"""`to_torch(failed_step=)`: what a step whose every real example failed does, in every lane and join.

`forebay.FailedStep.RAISE` (the default) raises at that step, naming `failed_step=`. `DELIVER` delivers it: every
output keeps its declared shape, each failed example's payload is zeros (ragged outputs empty, audio length 0,
patches the pad value), its slot keeps the identity of its planned example (row, position, epoch, label, fields),
and `failures` counts each failed example once. Every rank keeps the same step count, a partial tail is delivered
the same way, and a checkpoint resumes across the failed step. Beside other lanes (image + tensor, several
cameras), a slot any lane failed is replaced in every lane, and a step no slot of which survived in every lane is
lost as a whole.

Every dataset has ROWS rows whose rows `BAD` fail: in batches of two in plan order (`Shuffle.NONE`) steps 2 and 4
lose every example, the other steps none."""
from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay import writer
from forebay.options import Codec, DType

gpu = pytest.mark.skipif(os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1")
media = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")  # (the failures are the point)

ROWS = 10
BAD = (4, 5, 8, 9)
#: Rows of the joined dataset whose image fails, and whose tensor fails: each lane alone replaces its own
#: failures, but together they lose the steps of rows (4, 5) and (8, 9).
BAD_IMAGE, BAD_TENSOR = (4, 8), (5, 9)
LOST = (2, 4)  # (the steps of BAD in batches of two)


def _host(v: Any) -> Any:
    if hasattr(v, "detach"):
        return v.detach().cpu().numpy()
    return v


def _png(i: int) -> bytes:
    import io

    buf = io.BytesIO()
    Image.fromarray(np.full((10 + i % 3, 12, 3), 10 * i + 5, np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


GARBAGE = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)


class Data:
    """The datasets, built once per module."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self._made: dict[str, str] = {}

    def get(self, name: str) -> str:
        if name not in self._made:
            d = self.root / name
            d.mkdir()
            self._made[name] = getattr(self, f"_{name}")(d)
        return self._made[name]

    @staticmethod
    def _images(d: Path) -> str:
        """Row i: a solid PNG of 10 * i + 5 (garbage for BAD), label i, uid 2**53 + i, a list `hist` of i % 3 values
        and a (2, 3) float32 tensor of i + 1."""
        schema = {"image": writer.Blob(), "label": np.int64, "uid": np.int64, "hist": writer.List(np.int64),
                  "t": writer.Tensor(DType.FLOAT32, (2, 3))}
        writer.write(str(d), schema, [{
            "image": [GARBAGE if i in BAD else _png(i) for i in range(ROWS)], "label": list(range(ROWS)),
            "uid": [2**53 + i for i in range(ROWS)], "hist": [[2**60 + i] * (i % 3) for i in range(ROWS)],
            "t": [np.full((2, 3), i + 1, np.float32) for i in range(ROWS)]}])
        return str(d)

    @staticmethod
    def _split(d: Path) -> str:
        """As `_images`, with the images of BAD_IMAGE garbage and the tensors of BAD_TENSOR too long for (2, 3)."""
        schema = {"image": writer.Blob(), "label": np.int64, "uid": np.int64,
                  "t": writer.Tensor(DType.FLOAT32, (None, 3))}
        writer.write(str(d), schema, [{
            "image": [GARBAGE if i in BAD_IMAGE else _png(i) for i in range(ROWS)], "label": list(range(ROWS)),
            "uid": [2**53 + i for i in range(ROWS)],
            "t": [np.full((5 if i in BAD_TENSOR else 2, 3), i + 1, np.float32) for i in range(ROWS)]}])
        return str(d)

    @staticmethod
    def _tensors(d: Path) -> str:
        return Data._codec(d, Codec.RAW)

    @staticmethod
    def _fbzc(d: Path) -> str:
        return Data._codec(d, Codec.FBZC)

    @staticmethod
    def _codec(d: Path, codec: Codec) -> str:
        """Row i: a (2, 3) ragged float32 tensor of i + 1 (5 rows for BAD: too long for its column) and a uid."""
        schema = {"t": writer.Tensor(DType.FLOAT32, (None, 3), codec), "uid": np.int64}
        writer.write(str(d), schema, [{"t": [np.full((5 if i in BAD else 2, 3), i + 1, np.float32)
                                             for i in range(ROWS)], "uid": [2**53 + i for i in range(ROWS)]}])
        return str(d)

    @staticmethod
    def _clouds(d: Path) -> str:
        """Row i: a PLY cloud of 1 + i % 3 points (garbage for BAD) and a uid."""
        from test_decoders import cloud, ply

        writer.write(str(d), {"cloud": writer.Blob(), "uid": np.int64},
                     [{"cloud": [b"garbage" if i in BAD else ply(cloud(1 + i % 3)) for i in range(ROWS)],
                       "uid": [2**53 + i for i in range(ROWS)]}])
        return str(d)

    @staticmethod
    def _sounds(d: Path) -> str:
        """Row i: half a second of a tone (garbage for BAD), label i."""
        paths = []
        for i in range(ROWS):
            p = d / f"{i}.wav"
            if i in BAD:
                p.write_bytes(b"RIFF" + bytes(range(256)) * 8)
            else:
                _ffmpeg("-f", "lavfi", "-i", f"sine=frequency={200 * (i + 1)}:sample_rate=16000:duration=0.5", str(p))
            paths.append(str(p))
        forebay.index.table(str(d / "ds"), {"audio": paths, "label": list(range(ROWS))},
                            files={"audio": forebay.index.File()})
        return str(d / "ds")

    @staticmethod
    def _videos(d: Path) -> str:
        """Row i: a one-second video with audio, a second camera of the same file, a feature series of (2,) rows
        (16 per video, all i + 1), label i and uid 2**53 + i. Failures are injected (`_inject`)."""
        media, feats = [], []
        for i in range(ROWS):
            p = str(d / f"{i}.mp4")
            _ffmpeg("-f", "lavfi", "-i", f"testsrc2=duration=1:size=64x48:rate=16,hue=h={30 * i}", "-f", "lavfi",
                    "-i", f"sine=frequency={200 * (i + 1)}:sample_rate=16000:duration=1", "-c:v", "libx264", "-g",
                    "8", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", p)
            f = d / f"{i}.feat"
            f.write_bytes(np.full((16, 2), i + 1, np.float32).tobytes())
            media.append(p)
            feats.append(str(f))
        forebay.index.table(str(d / "ds"), {"media": media, "side": list(media), "feat": feats,
                                            "label": list(range(ROWS)), "uid": [2**53 + i for i in range(ROWS)]},
                            files={"media": forebay.index.File(), "side": forebay.index.File(),
                                   "feat": forebay.index.File()})
        return str(d / "ds")

    @staticmethod
    def _volumes(d: Path) -> str:
        """ROWS 16^3 volumes of value 100 + i (labels 1). Failures are injected (`_inject`)."""
        from forebay.tools.ingest_volumes import ingest

        vols = [(np.full((16, 16, 16), 100 + i, np.int16), np.ones((16, 16, 16), np.uint8), f"case{i}")
                for i in range(ROWS)]
        ingest(str(d / "vols"), vols, chunk=16)
        return str(d / "vols")


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Data:
    return Data(tmp_path_factory.mktemp("failed_step"))


def _zero(*keys: str) -> Callable[[dict[str, Any], int], None]:
    """Check that slot i of each output in `keys` is zeros."""

    def check(b: dict[str, Any], i: int) -> None:
        for k in keys:
            assert not np.asarray(b[k])[i].any(), f"{k}[{i}] is not zeroed"
    return check


def _empty(key: str) -> Callable[[dict[str, Any], int], None]:
    """Check that slot i of the ragged output `key` (offsets) is empty."""

    def check(b: dict[str, Any], i: int) -> None:
        off = np.asarray(b[forebay.keys.offsets_of(key)])
        assert off[i + 1] == off[i], f"{key}[{i}] is not empty"
    return check


def _solid(b: dict[str, Any], i: int) -> None:
    assert (np.asarray(b["image"])[i] == 10 * int(b["row"][i]) + 5).all(), i


def _tensor(b: dict[str, Any], i: int) -> None:
    assert (np.asarray(b["t"])[i] == int(b["row"][i]) + 1).all(), i


def _uid(b: dict[str, Any]) -> None:
    np.testing.assert_array_equal(np.asarray(b["uid"]).reshape(-1), 2**53 + np.asarray(b["row"]).reshape(-1))


def _label(b: dict[str, Any]) -> None:
    np.testing.assert_array_equal(np.asarray(b["label"]), np.asarray(b["row"]))


@dataclass(frozen=True)
class Case:
    """An executor: its dataset, pipeline, the checks of a lost slot and of a delivered one, the identity checks
    of a whole batch, and the rows to inject failures for (`Fault.Decode`, video and patches)."""

    ds: str
    make: Callable[[forebay.Plan], forebay.Pipeline]
    lost: list[Callable[[dict[str, Any], int], None]]
    good: list[Callable[[dict[str, Any], int], None]] = field(default_factory=list)
    ids: list[Callable[[dict[str, Any]], None]] = field(default_factory=list)
    inject: tuple[int, ...] = ()


def _image(p: forebay.Plan) -> forebay.Pipeline:
    return forebay.Pipeline(p).image().transform(forebay.Resize((8, 8)))


def _video(p: forebay.Plan) -> forebay.Pipeline:
    return forebay.Pipeline(p).video(frames=2).transform(forebay.Resize((16, 16)))


CASES: dict[str, Case] = {
    "image": Case("images", _image, [_zero("image")], [_solid], [_label]),
    "image+fields": Case("images", lambda p: _image(p).fields("uid", "hist"), [_zero("image")], [_solid],
                         [_label, _uid]),
    "image+tensor": Case("split", lambda p: _image(p).tensor("t", DType.FLOAT32, (2, 3), ragged=True).fields("uid"),
                         [_zero("image", "t", "t_len")], [_solid, _tensor], [_label, _uid]),
    "tensor-raw": Case("tensors", lambda p: forebay.Pipeline(p).tensor("t", DType.FLOAT32, (2, 3), ragged=True)
                       .fields("uid"), [_zero("t", "t_len")], [_tensor], [_uid]),
    "tensor-fbzc": Case("fbzc", lambda p: forebay.Pipeline(p).tensor("t", DType.FLOAT32, (2, 3), ragged=True),
                        [_zero("t", "t_len")], [_tensor]),
    "pointcloud": Case("clouds", lambda p: forebay.Pipeline(p).lane(forebay.Decoder("pointcloud", column="cloud"))
                       .fields("uid"), [_empty("points")], [], [_uid]),
    "audio": Case("sounds", lambda p: forebay.Pipeline(p).audio(rate=8000, seconds=0.25),
                  [_zero("audio", "length")]),
    "video": Case("videos", lambda p: _video(p).audio(rate=8000, seconds=0.25).fields("uid"),
                  [_zero("video", "audio")], [], [_label, _uid], inject=BAD),
    "video+features": Case("videos", lambda p: _video(p).tensor("feat", DType.FLOAT32, (2,), rate=8, seconds=0.25),
                           [_zero("video", "feat", "feat_len")], [], [_label], inject=BAD),
    "cameras": Case("videos", lambda p: _video(p).video(frames=2, column="side").fields("uid"),
                    [_zero("media", "side")], [], [_label, _uid], inject=BAD),
    "cameras+companions": Case("videos", lambda p: _video(p).audio(rate=8000, seconds=0.25)
                               .tensor("feat", DType.FLOAT32, (2,), rate=8, seconds=0.25)
                               .video(frames=2, column="side").fields("uid"),
                               [_zero("media", "side", "media.audio", "feat", "feat_len")], [], [_label, _uid], inject=BAD),
    "patches": Case("volumes", lambda p: forebay.Pipeline(p).patches(size=(8, 8, 8), samples=1),
                    [_zero("image", "label")], [], [], inject=BAD),
}
MEDIA = {"audio", "video", "video+features", "cameras", "cameras+companions"}
PARAMS = [pytest.param(name, dev, marks=([media] if name in MEDIA else []) + ([gpu] if dev == "cuda" else []),
                       id=f"{name}-{dev}") for name in CASES for dev in ("cpu", "cuda")]


def _pipe(data: Data, name: str, device: str, failed_step: forebay.FailedStep, batch: int = 2, world: int = 1,
          rank: int = 0, last: forebay.Last = forebay.Last.PARTIAL) -> forebay.Pipeline:
    c = CASES[name]
    plan = forebay.Plan(forebay.Dataset(data.get(c.ds)), global_batch_size=batch * world, seed=3, last=last,
                        world_size=world, rank=rank, shuffle=forebay.Shuffle.NONE)
    pipe = c.make(plan)
    return (pipe.to_numpy(failed_step=failed_step) if device == "cpu"
            else pipe.to_torch("cuda:0", failed_step=failed_step))


@contextmanager
def _inject(name: str) -> Iterator[None]:
    rows = list(CASES[name].inject)
    forebay._forebay.inject_failures(decode_rows=rows)
    try:
        yield
    finally:
        forebay._forebay.inject_failures()


def _batches(gen: Any, name: str, n: int | None = None) -> list[tuple[int, dict[str, Any]]]:
    out = []
    with _inject(name):
        try:
            for step, b in gen:
                out.append((step, {k: _host(v) for k, v in b.items()}))
                if n is not None and len(out) == n:
                    break
        finally:
            gen.close()
    return out


def _check(name: str, b: dict[str, Any]) -> int:
    """Check a delivered batch: each slot of a failed row lost (zeroed, its planned identity), the others intact;
    returns its failures."""
    c = CASES[name]
    rows = np.asarray(b["row"])
    rows = rows[:, 0] if rows.ndim > 1 else rows
    for check in c.ids:
        check(b)
    bad = BAD_IMAGE + BAD_TENSOR if c.ds == "split" else BAD
    for i, r in enumerate(rows.tolist()):
        for check in (c.lost if r in bad else c.good):
            check(b, i)
    return int(b["failures"])


@pytest.mark.parametrize(("name", "device"), PARAMS)
def test_raise_names_failed_step_at_the_lost_step(data: Data, name: str, device: str) -> None:
    pipe = _pipe(data, name, device, forebay.FailedStep.RAISE)
    seen: list[int] = []
    with _inject(name), pytest.raises(RuntimeError, match="failed_step=") as e:
        for step, _ in pipe.epoch(0):
            seen.append(step)
    assert seen == [0, 1], (seen, e.value)
    assert "step 2" in str(e.value)


@pytest.mark.parametrize(("name", "device"), PARAMS)
def test_deliver_zeroes_the_lost_step_and_keeps_its_identity(data: Data, name: str, device: str) -> None:
    from forebay._outputs import validate

    pipe = _pipe(data, name, device, forebay.FailedStep.DELIVER)
    got = _batches(pipe.epoch(0), name)
    assert [s for s, _ in got] == list(range(pipe.steps_per_epoch(0))) == list(range(ROWS // 2))
    outputs = pipe._outputs()
    for step, b in got:
        assert validate(outputs, b) == [], (name, step)
        rows = np.asarray(b["row"])
        rows = rows[:, 0] if rows.ndim > 1 else rows
        np.testing.assert_array_equal(rows, [2 * step, 2 * step + 1])  # (the planned examples, failed or not)
        np.testing.assert_array_equal(np.asarray(b["position"]), [2 * step, 2 * step + 1])
        assert _check(name, b) == (2 if step in LOST else 0), step


def test_the_python_stage_raises_under_either_setting(data: Data) -> None:
    def fn(s: dict[str, Any]) -> dict[str, Any]:
        if int(s["row"]) in BAD:
            raise ValueError("bad row")
        return {"r": np.int64(s["row"])}

    plan = forebay.Plan(forebay.Dataset(data.get("images")), global_batch_size=2, seed=0,
                        shuffle=forebay.Shuffle.NONE)
    for fs in forebay.FailedStep:
        pipe = forebay.Pipeline(plan).python(fn, columns=(), on_error=forebay.OnError.REPLACE).to_numpy(failed_step=fs)
        with pytest.raises(RuntimeError, match="does not apply to Pipeline.python"):
            list(pipe.epoch(0))


TAIL = [p for p in PARAMS if p.values[0] in ("image", "image+tensor", "tensor-raw", "pointcloud", "audio", "video",
                                              "patches")]


@pytest.mark.parametrize(("name", "device"), TAIL)
def test_a_lost_partial_tail_is_delivered(data: Data, name: str, device: str) -> None:
    # Batches of four: step 1 (rows 4..7) replaces its failed examples, the tail (rows 8, 9) loses both.
    pipe = _pipe(data, name, device, forebay.FailedStep.DELIVER, batch=4)
    got = _batches(pipe.epoch(0), name)
    assert len(got) == pipe.steps_per_epoch(0) == 3
    tail = got[-1][1]
    rows = np.asarray(tail["row"])
    np.testing.assert_array_equal(rows[:, 0] if rows.ndim > 1 else rows, [8, 9])
    assert _check(name, tail) == 2
    assert sum(int(b["failures"]) for _, b in got) == len(BAD)


@pytest.mark.parametrize(("name", "device"), TAIL)
def test_two_ranks_keep_the_same_step_count(data: Data, name: str, device: str) -> None:
    # Global batches of four on two ranks: rank 0 holds rows 4, 5 of step 1 (lost) and rank 1 rows 6, 7 (intact);
    # the tail's rows 8, 9 are rank 0's (lost), rank 1's tail is padding.
    counts = []
    for rank in range(2):
        pipe = _pipe(data, name, device, forebay.FailedStep.DELIVER, world=2, rank=rank)
        got = _batches(pipe.epoch(0), name)
        assert len(got) == pipe.steps_per_epoch(0)
        counts.append(len(got))
        for _, b in got:
            _check(name, b)
        assert int(got[1][1]["failures"]) == (2 if rank == 0 else 0)
    assert counts[0] == counts[1] == 3
    # Under RAISE, rank 0 raises at its lost step 1; rank 1 loses no step (the tail's real examples, rows 8 and 9,
    # are rank 0's).
    with pytest.raises(RuntimeError, match="step 1 failed"):
        _batches(_pipe(data, name, device, forebay.FailedStep.RAISE, world=2, rank=0).epoch(0), name)
    assert len(_batches(_pipe(data, name, device, forebay.FailedStep.RAISE, world=2, rank=1).epoch(0), name)) == 3


@pytest.mark.parametrize(("name", "device"), TAIL)
def test_a_checkpoint_resumes_across_the_lost_step(data: Data, name: str, device: str) -> None:
    def pipe() -> forebay.Pipeline:
        return _pipe(data, name, device, forebay.FailedStep.DELIVER, last=forebay.Last.WRAP)

    straight = _batches(pipe().steps(), name, 6)
    first = pipe()
    _batches(first.steps(), name, 2)
    state = first.state_dict()
    again = pipe()
    again.load_state_dict(state)
    resumed = _batches(again.steps(), name, 4)
    assert [s for s, _ in resumed] == [s for s, _ in straight[2:]] == [2, 3, 4, 5]
    for (s, a), (_, b) in zip(resumed, straight[2:]):
        assert a.keys() == b.keys()
        for k in a:
            if isinstance(a[k], np.ndarray):
                np.testing.assert_array_equal(a[k], b[k], err_msg=f"step {s}: {k}")
            else:
                assert a[k] == b[k], f"step {s}: {k}"


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_a_lost_step_of_image_clips_zeroes_every_frame(data: Data, device: str) -> None:
    """A clip is one example: a step whose every clip shows a failed frame is delivered with every frame of its
    clips zeroed, the frames that decoded included, and each clip counted once."""
    units = forebay.ClipUnits(first=[0, 1, 3, 7], rows=[2] * 4, box=[(0, 0, 12, 10)] * 4)
    plan = forebay.Plan(forebay.Dataset(data.get("images")), global_batch_size=2, seed=0,
                        shuffle=forebay.Shuffle.NONE)
    p = forebay.Pipeline(plan).image(clips=forebay.Clips(2, units)).transform(forebay.Resize((8, 8))).fields("uid")
    for fs in forebay.FailedStep:
        pipe = (p.to_numpy(failed_step=fs) if device == "cpu" else p.to_torch("cuda:0", failed_step=fs))
        if fs is forebay.FailedStep.RAISE:
            with pytest.raises(RuntimeError, match="step 1 failed"):
                _batches(pipe.epoch(0), "image")
            continue
        got = _batches(pipe.epoch(0), "image")
        assert len(got) == 2
        (_, a), (_, b) = got
        assert int(a["failures"]) == 0 and (np.asarray(a["image"]) != 0).all()
        np.testing.assert_array_equal(np.asarray(b["row"]), [[3, 4], [7, 8]])
        np.testing.assert_array_equal(np.asarray(b["unit"]), [2, 3])
        _uid(b)
        assert int(b["failures"]) == 2 and not np.asarray(b["image"]).any()
