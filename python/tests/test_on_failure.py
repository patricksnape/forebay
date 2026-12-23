"""`to_torch(on_failure=)`: what a failed example becomes, in every lane and join.

`forebay.OnFailure.REPLACE` (the default) replaces it by another of its step, and a step whose every
real example failed by the batch of a step nearby. `REPLACE_OR_ZERO` delivers
such a step zeroed, and `ZERO` zeroes each failed example: every output keeps its declared shape,
each failed example's payload is zeros (ragged outputs empty, audio length 0, patches the pad
value), its slot keeps the identity of its planned example (row, position, epoch, label, fields),
and `failures` counts each failed example once. `batch["valid"]` (`forebay.keys.Meta.VALID`) is
False at each slot delivered zeroed and True at every other, in every batch of a run that can zero
and in none of a `REPLACE` run. Every rank keeps the same step count, a partial tail is delivered
the same way, and a checkpoint resumes across the failed step. Beside other lanes (image + tensor,
several cameras), a slot any lane failed is replaced in every lane, and a step no slot of which
survived in every lane is lost as a whole.

Every dataset has ROWS rows whose rows `BAD` fail: in batches of two in plan order (`Shuffle.NONE`)
steps 2 and 4 lose every example, the other steps none."""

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
from _corrupt import corrupt_arrays
from forebay import writer
from forebay.options import Codec, DType

gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
)
media = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
# The failures are the point.
pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

ROWS = 10
BAD = (4, 5, 8, 9)
#: The joined dataset's rows whose image fails, and whose tensor fails: each lane alone replaces its
#: own failures, but together they lose the steps of rows (4, 5) and (8, 9).
BAD_IMAGE, BAD_TENSOR = (4, 8), (5, 9)
# The steps of BAD in batches of two.
LOST = (2, 4)
#: Frames stored as image rows, two per track, and the failing ones (one in each of the last two).
FRAMES, BAD_FRAMES = 8, (4, 7)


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


def _arrays() -> list[np.ndarray]:
    """Row i's (2, 3) array of i + 1."""
    return [np.full((2, 3), i + 1, np.float32) for i in range(ROWS)]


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
        """Row i: a solid PNG of 10 * i + 5 (garbage for BAD), label i, uid 2**53 + i, a list `hist`
        of i % 3 values and a (2, 3) float32 tensor of i + 1."""
        schema = {
            "image": writer.Blob(),
            "label": np.int64,
            "uid": np.int64,
            "hist": writer.List(np.int64),
            "t": writer.Tensor(DType.FLOAT32, (2, 3)),
        }
        writer.write(
            str(d),
            schema,
            [
                {
                    "image": [GARBAGE if i in BAD else _png(i) for i in range(ROWS)],
                    "label": list(range(ROWS)),
                    "uid": [2**53 + i for i in range(ROWS)],
                    "hist": [[2**60 + i] * (i % 3) for i in range(ROWS)],
                    "t": [np.full((2, 3), i + 1, np.float32) for i in range(ROWS)],
                }
            ],
        )
        return str(d)

    @staticmethod
    def _frames(d: Path) -> str:
        """FRAMES rows of video frames, two per track (`track` i // 2) with a box over the whole
        frame: the frames of BAD_FRAMES are garbage, so tracks 0 and 1 decode and tracks 2 and 3
        each have one failed frame."""
        schema = {
            "image": writer.Blob(),
            "uid": np.int64,
            "track": np.int64,
            "box_x0": np.int64,
            "box_y0": np.int64,
            "box_x1": np.int64,
            "box_y1": np.int64,
        }
        writer.write(
            str(d),
            schema,
            [
                {
                    "image": [GARBAGE if i in BAD_FRAMES else _png(i) for i in range(FRAMES)],
                    "uid": [2**53 + i for i in range(FRAMES)],
                    "track": [i // 2 for i in range(FRAMES)],
                    "box_x0": [0] * FRAMES,
                    "box_y0": [0] * FRAMES,
                    "box_x1": [12] * FRAMES,
                    "box_y1": [10] * FRAMES,
                }
            ],
        )
        return str(d)

    @staticmethod
    def _split(d: Path) -> str:
        """As `_images`, with the images of BAD_IMAGE garbage and the tensors of BAD_TENSOR
        corrupt."""
        schema = {
            "image": writer.Blob(),
            "label": np.int64,
            "uid": np.int64,
            "t": writer.Tensor(DType.FLOAT32, (None, 3)),
        }
        with corrupt_arrays("t", BAD_TENSOR):
            writer.write(
                str(d),
                schema,
                [
                    {
                        "image": [GARBAGE if i in BAD_IMAGE else _png(i) for i in range(ROWS)],
                        "label": list(range(ROWS)),
                        "uid": [2**53 + i for i in range(ROWS)],
                        "t": _arrays(),
                    }
                ],
            )
        return str(d)

    @staticmethod
    def _tensors(d: Path) -> str:
        return Data._codec(d, Codec.RAW)

    @staticmethod
    def _fbzc(d: Path) -> str:
        return Data._codec(d, Codec.FBZC)

    @staticmethod
    def _codec(d: Path, codec: Codec) -> str:
        """Row i: a (2, 3) ragged float32 tensor of i + 1 (corrupt for BAD) and a uid."""
        schema = {"t": writer.Tensor(DType.FLOAT32, (None, 3), codec=codec), "uid": np.int64}
        with corrupt_arrays("t", BAD):
            writer.write(
                str(d),
                schema,
                [
                    {
                        "t": _arrays(),
                        "uid": [2**53 + i for i in range(ROWS)],
                    }
                ],
            )
        return str(d)

    @staticmethod
    def _clouds(d: Path) -> str:
        """Row i: a PLY cloud of 1 + i % 3 points (garbage for BAD) and a uid."""
        from test_decoders import cloud, ply

        writer.write(
            str(d),
            {"cloud": writer.Blob(), "uid": np.int64},
            [
                {
                    "cloud": [
                        b"garbage" if i in BAD else ply(cloud(1 + i % 3)) for i in range(ROWS)
                    ],
                    "uid": [2**53 + i for i in range(ROWS)],
                }
            ],
        )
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
                _ffmpeg(
                    "-f",
                    "lavfi",
                    "-i",
                    f"sine=frequency={200 * (i + 1)}:sample_rate=16000:duration=0.5",
                    str(p),
                )
            paths.append(str(p))
        forebay.index.table(
            str(d / "ds"),
            {"audio": paths, "label": list(range(ROWS))},
            file_columns={"audio": forebay.index.File()},
        )
        return str(d / "ds")

    @staticmethod
    def _videos(d: Path) -> str:
        """Row i: a one-second video with audio, a second camera of the same file, a feature series
        of (2,) rows (16 per video, all i + 1), label i and uid 2**53 + i. Failures are injected
        (`_inject`)."""
        media, feats = [], []
        for i in range(ROWS):
            p = str(d / f"{i}.mp4")
            _ffmpeg(
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=duration=1:size=64x48:rate=16,hue=h={30 * i}",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={200 * (i + 1)}:sample_rate=16000:duration=1",
                "-c:v",
                "libx264",
                "-g",
                "8",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                p,
            )
            f = d / f"{i}.feat"
            f.write_bytes(np.full((16, 2), i + 1, np.float32).tobytes())
            media.append(p)
            feats.append(str(f))
        forebay.index.table(
            str(d / "ds"),
            {
                "media": media,
                "side": list(media),
                "feat": feats,
                "label": list(range(ROWS)),
                "uid": [2**53 + i for i in range(ROWS)],
            },
            file_columns={
                "media": forebay.index.File(),
                "side": forebay.index.File(),
                "feat": forebay.index.File(),
            },
        )
        return str(d / "ds")

    @staticmethod
    def _volumes(d: Path) -> str:
        """ROWS 16^3 volumes of value 100 + i (labels 1). Failures are injected (`_inject`)."""
        from forebay.tools.ingest_volumes import ingest

        vols = [
            (np.full((16, 16, 16), 100 + i, np.int16), np.ones((16, 16, 16), np.uint8), f"case{i}")
            for i in range(ROWS)
        ]
        ingest(str(d / "vols"), vols, chunk=16)
        return str(d / "vols")


@pytest.fixture(scope="module")
def data(tmp_path_factory: pytest.TempPathFactory) -> Data:
    return Data(tmp_path_factory.mktemp("on_failure"))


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
    np.testing.assert_array_equal(
        np.asarray(b["uid"]).reshape(-1), 2**53 + np.asarray(b["row"]).reshape(-1)
    )


def _label(b: dict[str, Any]) -> None:
    np.testing.assert_array_equal(np.asarray(b["label"]), np.asarray(b["row"]))


@dataclass(frozen=True)
class Case:
    """An executor: its dataset, pipeline, the checks of a lost slot and of a delivered one, the
    identity checks of a whole batch, and the rows to inject failures for (`Fault.Decode`, video and
    patches)."""

    ds: str
    make: Callable[[forebay.Plan], forebay.Pipeline]
    lost: list[Callable[[dict[str, Any], int], None]]
    good: list[Callable[[dict[str, Any], int], None]] = field(default_factory=list)
    ids: list[Callable[[dict[str, Any]], None]] = field(default_factory=list)
    inject: tuple[int, ...] = ()
    units: forebay.units.Unit = field(default_factory=forebay.Rows)


def _image(p: forebay.Plan, *more: Any) -> forebay.Pipeline:
    return forebay.Pipeline(p, forebay.Image(), forebay.Fields("label"), *more).transform(
        forebay.Resize((8, 8))
    )


def _video(
    p: forebay.Plan, *more: Any, audio: bool = False, name: str | None = None
) -> forebay.Pipeline:
    video = forebay.Video(
        name=name, audio=forebay.ClipAudio(rate=8000, seconds=0.25) if audio else None
    )
    cameras = [s.key for s in (video, *more) if isinstance(s, forebay.Video)]
    return forebay.Pipeline(p, video, forebay.Fields("label"), *more).transform(
        forebay.Resize((16, 16)), columns=cameras
    )


_FEAT = forebay.Tensor("feat", dtype=DType.FLOAT32, shape=(2,), rate=8, seconds=0.25)
_CLIPS = forebay.Clips(frames=2)

CASES: dict[str, Case] = {
    "image": Case("images", _image, [_zero("image")], [_solid], [_label]),
    "image+fields": Case(
        "images",
        lambda p: _image(p, forebay.Fields("uid", "hist")),
        [_zero("image")],
        [_solid],
        [_label, _uid],
    ),
    "image+tensor": Case(
        "split",
        lambda p: _image(p, forebay.Tensor("t", pad=2), forebay.Fields("uid")),
        [_zero("image", "t", "t_len")],
        [_solid, _tensor],
        [_label, _uid],
    ),
    "tensor-raw": Case(
        "tensors",
        lambda p: forebay.Pipeline(p, forebay.Tensor("t", pad=2), forebay.Fields("uid")),
        [_zero("t", "t_len")],
        [_tensor],
        [_uid],
    ),
    "tensor-fbzc": Case(
        "fbzc",
        lambda p: forebay.Pipeline(p, forebay.Tensor("t", pad=2)),
        [_zero("t", "t_len")],
        [_tensor],
    ),
    "pointcloud": Case(
        "clouds",
        lambda p: forebay.Pipeline(
            p, forebay.Tensor("cloud", decoder=forebay.Decoder("pointcloud")), forebay.Fields("uid")
        ),
        [_empty("cloud")],
        [],
        [_uid],
    ),
    "audio": Case(
        "sounds",
        lambda p: forebay.Pipeline(p, forebay.Audio(rate=8000)),
        [_zero("audio", "length")],
        units=forebay.Spans(seconds=0.25),
    ),
    "video": Case(
        "videos",
        lambda p: _video(p, forebay.Fields("uid"), audio=True),
        [_zero("video", "audio")],
        [],
        [_label, _uid],
        inject=BAD,
        units=_CLIPS,
    ),
    "video+features": Case(
        "videos",
        lambda p: _video(p, _FEAT),
        [_zero("video", "feat", "feat_len")],
        [],
        [_label],
        inject=BAD,
        units=_CLIPS,
    ),
    "cameras": Case(
        "videos",
        lambda p: _video(
            p, forebay.Video("side", name="side"), forebay.Fields("uid"), name="media"
        ),
        [_zero("media", "side")],
        [],
        [_label, _uid],
        inject=BAD,
        units=_CLIPS,
    ),
    "cameras+companions": Case(
        "videos",
        lambda p: _video(
            p,
            _FEAT,
            forebay.Video("side", name="side"),
            forebay.Fields("uid"),
            audio=True,
            name="media",
        ),
        [_zero("media", "side", "media_audio", "feat", "feat_len")],
        [],
        [_label, _uid],
        inject=BAD,
        units=_CLIPS,
    ),
    "patches": Case(
        "volumes",
        lambda p: forebay.Pipeline(
            p,
            forebay.Tensor("image", role=forebay.Role.IMAGE),
            forebay.Tensor("label", role=forebay.Role.MASK, belongs_to="image"),
        ),
        [_zero("image", "label")],
        [],
        [],
        inject=BAD,
        units=forebay.Boxes(
            size=(8, 8, 8), per_row=1, center=forebay.Foreground("label", fraction=0.5)
        ),
    ),
}
MEDIA = {"audio", "video", "video+features", "cameras", "cameras+companions"}
PARAMS = [
    pytest.param(
        name,
        dev,
        marks=([media] if name in MEDIA else []) + ([gpu] if dev == "cuda" else []),
        id=f"{name}-{dev}",
    )
    for name in CASES
    for dev in ("cpu", "cuda")
]


def _pipe(
    data: Data,
    name: str,
    device: str,
    on_failure: forebay.OnFailure,
    batch: int = 2,
    world: int = 1,
    rank: int = 0,
    last: forebay.Last = forebay.Last.PARTIAL,
    stage: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> forebay.Pipeline:
    c = CASES[name]
    plan = forebay.Plan(
        forebay.Dataset(data.get(c.ds)),
        global_batch_size=batch * world,
        seed=3,
        last=last,
        world_size=world,
        rank=rank,
        shuffle=forebay.Shuffle.NONE,
        units=c.units,
    )
    pipe = c.make(plan)
    if stage is not None:
        pipe = pipe.map(stage)
    return (
        pipe.to_numpy(on_failure=on_failure)
        if device == "cpu"
        else pipe.to_torch("cuda:0", on_failure=on_failure)
    )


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


def _on_output(valid: Any, b: dict[str, Any]) -> np.ndarray:
    """`valid` as NumPy, after checking it is a bool per sample on the output device: the GPU of the
    batch's payload for to_torch("cuda:0"), NumPy for to_numpy()."""
    gpu = [v for v in b.values() if getattr(getattr(v, "device", None), "type", None) == "cuda"]
    if not gpu:
        assert isinstance(valid, np.ndarray) and valid.dtype == np.bool_, valid
        return valid
    import torch

    assert (
        isinstance(valid, torch.Tensor)
        and valid.dtype == torch.bool
        and valid.device == gpu[0].device
    ), valid
    return valid.cpu().numpy()


def _check(name: str, b: dict[str, Any]) -> int:
    """Check a delivered batch: each slot of a failed row lost (zeroed, its planned identity, not
    `valid`), the others intact and `valid`; returns its failures."""
    c = CASES[name]
    rows = np.asarray(b["row"])
    rows = rows[:, 0] if rows.ndim > 1 else rows
    for check in c.ids:
        check(b)
    bad = BAD_IMAGE + BAD_TENSOR if c.ds == "split" else BAD
    valid = _on_output(b[forebay.keys.Meta.VALID], b)
    # (a replaced slot holds its substitute's row: only slots delivered zeroed hold a failed row)
    np.testing.assert_array_equal(valid, [r not in bad for r in rows.tolist()])
    for i, r in enumerate(rows.tolist()):
        for check in c.lost if r in bad else c.good:
            check(b, i)
    return int(b["failures"])


@pytest.mark.parametrize(("name", "device"), PARAMS)
def test_replace_takes_a_whole_batch_nearby_for_a_lost_step(
    data: Data, name: str, device: str
) -> None:
    pipe = _pipe(data, name, device, forebay.OnFailure.REPLACE)
    got = _batches(pipe.epoch(0), name)
    assert [s for s, _ in got] == list(range(ROWS // 2))
    for step, b in got:
        assert forebay.keys.Meta.VALID not in b
        rows = np.asarray(b["row"])
        rows = rows[:, 0] if rows.ndim > 1 else rows
        # The step before, as the plan makes it: its samples whole, in every source.
        of = step - 1 if step in LOST else step
        assert rows.tolist() == np.asarray(b["position"]).tolist() == [2 * of, 2 * of + 1]
        for check in CASES[name].ids:
            check(b)
        for i in range(2):
            for check in CASES[name].good:
                check(b, i)
        assert int(b["failures"]) == (2 if step in LOST else 0)
    # The failures are those of the step's own samples, each named once per source that lost it.
    failed = pipe.failed_samples()
    assert {(s.step, s.row) for s in failed} == {(r // 2, r) for r in BAD}
    assert all(s.reason for s in failed)


def test_a_step_with_no_batch_near_it_raises_a_typed_error(tmp_path: Path) -> None:
    writer.write(str(tmp_path / "ds"), {"image": writer.Blob()}, [{"image": [GARBAGE] * 8}])
    plan = forebay.Plan(forebay.Dataset(str(tmp_path / "ds")), global_batch_size=2, seed=0)
    pipe = forebay.Pipeline(plan, forebay.Image()).transform(forebay.Resize((8, 8))).to_numpy()
    with pytest.raises(forebay.errors.StepFailed, match="on_failure=") as e:
        next(iter(pipe))
    assert e.value.step == 0 and len(e.value.samples) == 2
    assert all(s.step == 0 and s.reason in str(e.value) for s in e.value.samples)
    # The refused step is the one a checkpoint resumes at.
    assert pipe.state_dict()["step"] == 0


@pytest.mark.parametrize(("name", "device"), PARAMS)
def test_replace_or_zero_zeroes_the_lost_step_and_keeps_its_identity(
    data: Data, name: str, device: str
) -> None:
    from forebay._outputs import validate

    pipe = _pipe(data, name, device, forebay.OnFailure.REPLACE_OR_ZERO)
    got = _batches(pipe.epoch(0), name)
    assert [s for s, _ in got] == list(range(pipe.plan.steps(0))) == list(range(ROWS // 2))
    outputs = pipe._outputs()
    for step, b in got:
        assert validate(outputs, b) == [], (name, step)
        rows = np.asarray(b["row"])
        rows = rows[:, 0] if rows.ndim > 1 else rows
        # The planned examples, failed or not.
        np.testing.assert_array_equal(rows, [2 * step, 2 * step + 1])
        np.testing.assert_array_equal(np.asarray(b["position"]), [2 * step, 2 * step + 1])
        assert _check(name, b) == (2 if step in LOST else 0), step
        assert b["valid"].tolist() == [step not in LOST] * 2, step


@pytest.mark.parametrize(("name", "device"), PARAMS)
def test_valid_is_on_the_output_device_and_a_map_keeps_it(
    data: Data, name: str, device: str
) -> None:
    """`valid` is a bool per sample on the output device (the loss is masked there), declared for
    item_at, and reserved: a map stage that drops it raises."""
    pipe = _pipe(data, name, device, forebay.OnFailure.REPLACE_OR_ZERO)
    gen = pipe.epoch(0)
    with _inject(name):
        try:
            for step, b in gen:
                assert _on_output(b["valid"], b).shape == (len(b["position"]),)
                if step == LOST[0]:
                    break
        finally:
            gen.close()
    assert pipe._outputs()["valid"].dtype is DType.BOOL

    def drop(b: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in b.items() if k != "valid"}

    with _inject(name), pytest.raises(RuntimeError, match="removed batch\\['valid'\\]"):
        next(iter(_pipe(data, name, device, forebay.OnFailure.REPLACE_OR_ZERO, stage=drop)))
    kept = _batches(
        _pipe(data, name, device, forebay.OnFailure.REPLACE_OR_ZERO, stage=lambda b: b).epoch(0),
        name,
    )
    assert [b["valid"].tolist() for _, b in kept] == [[s not in LOST] * 2 for s, _ in kept]


def test_the_python_stage_at_a_lost_step(data: Data) -> None:
    def fn(s: dict[str, Any]) -> dict[str, Any]:
        if int(s["row"]) in BAD:
            raise ValueError("bad row")
        return {"r": np.int64(s["row"])}

    plan = forebay.Plan(
        forebay.Dataset(data.get("images")),
        global_batch_size=2,
        seed=0,
        shuffle=forebay.Shuffle.NONE,
    )
    for fs in forebay.OnFailure:
        pipe = forebay.Pipeline(
            plan, forebay.Python(fn, columns=(), on_error=forebay.OnError.REPLACE)
        ).to_numpy(on_failure=fs)
        if fs is forebay.OnFailure.REPLACE:
            got = {s: b for s, b in pipe.epoch(0)}
            assert [got[s]["r"].tolist() for s in range(5)] == [
                [0, 1],
                [2, 3],
                [2, 3],
                [6, 7],
                [6, 7],
            ]
            assert got[2]["failures"] == 2
            continue
        # (nothing to zero: the shape of an output is known from another's)
        with pytest.raises(RuntimeError, match="in the Python function") as e:
            list(pipe.epoch(0))
        assert isinstance(e.value, forebay.errors.StepFailed) and e.value.step == LOST[0]
        assert isinstance(e.value.__cause__, ValueError)
        assert [(s.row, "bad row" in s.reason) for s in e.value.samples] == [(4, True), (5, True)]


@pytest.mark.parametrize(("name", "device"), PARAMS)
def test_zero_zeroes_each_failed_example_in_its_slot(data: Data, name: str, device: str) -> None:
    """Batches of four: step 1 holds two failed rows beside two good ones, and the tail two failed
    rows. Every slot keeps its planned row, in every source."""
    pipe = _pipe(data, name, device, forebay.OnFailure.ZERO, batch=4)
    got = _batches(pipe.epoch(0), name)
    assert len(got) == 3
    for step, b in got:
        rows = np.asarray(b["row"])
        rows = rows[:, 0] if rows.ndim > 1 else rows
        planned = list(range(4 * step, min(4 * step + 4, ROWS)))
        assert rows.tolist() == np.asarray(b["position"]).tolist() == planned
        assert _check(name, b) == len(set(planned) & set(BAD))
    failed = pipe.failed_samples()
    assert {(s.step, s.row) for s in failed} == {(r // 4, r) for r in BAD}


def test_the_python_stage_zeroes_a_failed_sample(data: Data) -> None:
    def fn(s: dict[str, Any]) -> dict[str, Any]:
        if int(s["row"]) in BAD:
            raise ValueError("bad row")
        return {"r": np.full(3, s["row"] + 1), "n": int(s["row"]) + 1, "text": "x"}

    plan = forebay.Plan(
        forebay.Dataset(data.get("images")),
        global_batch_size=4,
        seed=0,
        shuffle=forebay.Shuffle.NONE,
    )
    pipe = forebay.Pipeline(
        plan, forebay.Python(fn, columns=(), on_error=forebay.OnError.REPLACE)
    ).to_numpy(on_failure=forebay.OnFailure.ZERO)
    b = pipe.batch_at(1)
    assert b["row"].tolist() == [4, 5, 6, 7] and b["valid"].tolist() == [False, False, True, True]
    assert b["r"].tolist() == [[0] * 3, [0] * 3, [7] * 3, [8] * 3] and b["n"].tolist() == [
        0,
        0,
        7,
        8,
    ]
    assert b["text"] == ["", "", "x", "x"] and b["failures"] == 2


TAIL = [
    p
    for p in PARAMS
    if p.values[0]
    in ("image", "image+tensor", "tensor-raw", "pointcloud", "audio", "video", "patches")
]


@pytest.mark.parametrize(("name", "device"), TAIL)
def test_a_lost_partial_tail_is_delivered(data: Data, name: str, device: str) -> None:
    # Batches of four: step 1 (rows 4..7) replaces its failures; the tail (rows 8, 9) loses both.
    pipe = _pipe(data, name, device, forebay.OnFailure.REPLACE_OR_ZERO, batch=4)
    got = _batches(pipe.epoch(0), name)
    assert len(got) == pipe.plan.steps(0) == 3
    tail = got[-1][1]
    rows = np.asarray(tail["row"])
    np.testing.assert_array_equal(rows[:, 0] if rows.ndim > 1 else rows, [8, 9])
    assert _check(name, tail) == 2
    assert sum(int(b["failures"]) for _, b in got) == len(BAD)


@pytest.mark.parametrize(("name", "device"), TAIL)
def test_two_ranks_keep_the_same_step_count(data: Data, name: str, device: str) -> None:
    # Global batches of four on two ranks: step 1 is rows 4, 5 on rank 0 (lost) and 6, 7 on rank 1
    # (intact); the tail's rows 8, 9 are rank 0's (lost), rank 1's tail is padding.
    counts = []
    for rank in range(2):
        pipe = _pipe(data, name, device, forebay.OnFailure.REPLACE_OR_ZERO, world=2, rank=rank)
        got = _batches(pipe.epoch(0), name)
        assert len(got) == pipe.plan.steps(0)
        counts.append(len(got))
        for _, b in got:
            _check(name, b)
        assert int(got[1][1]["failures"]) == (2 if rank == 0 else 0)
    assert counts[0] == counts[1] == 3
    # Under REPLACE too: rank 0 takes its own step 0 for step 1.
    for rank in range(2):
        pipe = _pipe(data, name, device, forebay.OnFailure.REPLACE, world=2, rank=rank)
        got = _batches(pipe.epoch(0), name)
        assert [s for s, _ in got] == [0, 1, 2]
        if rank == 0:
            np.testing.assert_array_equal(np.asarray(got[1][1]["row"]).reshape(2, -1)[:, 0], [0, 1])


@pytest.mark.parametrize(("name", "device"), TAIL)
def test_a_checkpoint_resumes_across_the_lost_step(data: Data, name: str, device: str) -> None:
    def pipe() -> forebay.Pipeline:
        return _pipe(data, name, device, forebay.OnFailure.REPLACE_OR_ZERO, last=forebay.Last.WRAP)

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
    """A clip is one example: a step whose every clip shows a failed frame is delivered with every
    frame of its clips zeroed, the frames that decoded included, and each clip counted once."""
    plan = forebay.Plan(
        forebay.Dataset(data.get("frames")),
        global_batch_size=2,
        seed=0,
        shuffle=forebay.Shuffle.NONE,
        units=forebay.Clips(frames=2, group="track", crop="box"),
    )
    p = forebay.Pipeline(plan, forebay.Image(), forebay.Fields("uid")).transform(
        forebay.Resize((8, 8))
    )
    for fs in forebay.OnFailure:
        pipe = p.to_numpy(on_failure=fs) if device == "cpu" else p.to_torch("cuda:0", on_failure=fs)
        if fs is forebay.OnFailure.REPLACE:
            (_, a), (_, b) = _batches(pipe.epoch(0), "image")
            np.testing.assert_array_equal(a["row"], b["row"])
            np.testing.assert_array_equal(a["image"], b["image"])
            assert int(b["failures"]) == 2
            continue
        got = _batches(pipe.epoch(0), "image")
        assert len(got) == 2
        (_, a), (_, b) = got
        assert int(a["failures"]) == 0 and (np.asarray(a["image"]) != 0).all()
        np.testing.assert_array_equal(np.asarray(b["row"]), [[4, 5], [6, 7]])
        np.testing.assert_array_equal(np.asarray(b["unit"]), [2, 3])
        _uid(b)
        assert int(b["failures"]) == 2 and not np.asarray(b["image"]).any()
        # One per clip.
        assert a["valid"].tolist() == [True, True] and b["valid"].tolist() == [
            False,
            False,
        ]


def test_engines_that_never_zero_deliver_valid_all_true(data: Data, tmp_path: Path) -> None:
    """Under `REPLACE_OR_ZERO` every batch has `valid`, from engines that replace or raise but never
    zero (the Python stage, tokens) too: all True. Under `REPLACE` it is absent, and a field may
    then take the name."""
    plan = forebay.Plan(
        forebay.Dataset(data.get("images")),
        global_batch_size=4,
        seed=0,
        shuffle=forebay.Shuffle.NONE,
        last=forebay.Last.PARTIAL,
    )
    python = forebay.Pipeline(plan, forebay.Python(lambda s: {"r": np.int64(s["row"])}, columns=()))
    np.save(tmp_path / "x.npy", np.arange(3000, dtype=np.uint32))
    (tmp_path / "tok").mkdir()
    ix = forebay.index.tokens(str(tmp_path / "tok"), str(tmp_path / "x.npy"))
    tokens = forebay.Pipeline(
        forebay.Plan(ix.dataset, global_batch_size=4, seed=0, units=forebay.TokenWindows(10)),
        forebay.Tokens(),
    )
    for p, steps in ((python, None), (tokens, 3)):
        got = list(p.to_numpy(on_failure=forebay.OnFailure.REPLACE_OR_ZERO).epoch(0))[:steps]
        assert got and all(b["valid"].tolist() == [True] * len(b["row"]) for _, b in got)
        assert all("valid" not in b for _, b in list(p.to_numpy().epoch(0))[:steps])

    (tmp_path / "named").mkdir()
    writer.write(
        str(tmp_path / "named"),
        {"image": writer.Blob(), "label": np.int64, "valid": np.int64},
        [{"image": [_png(i) for i in range(4)], "label": list(range(4)), "valid": [1, 0, 1, 1]}],
    )
    named = forebay.Pipeline(
        forebay.Plan(
            forebay.Dataset(str(tmp_path / "named")),
            global_batch_size=4,
            seed=0,
            shuffle=forebay.Shuffle.NONE,
        ),
        forebay.Image(),
        forebay.Fields("valid"),
    ).transform(forebay.Resize((8, 8)))
    assert np.asarray(next(iter(named.to_numpy()))[1]["valid"]).tolist() == [1, 0, 1, 1]
    with pytest.raises(ValueError, match="'valid' is a key forebay writes"):
        next(iter(named.to_numpy(on_failure=forebay.OnFailure.REPLACE_OR_ZERO)))
