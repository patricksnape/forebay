"""Datasets with damaged files: a run goes on, and every sample it delivers is whole and in time.

Each sample carries its row, and each clip its time, in every source: a clip's picture shows both,
and its sound has the row as its pitch and the time as its loudness. A sample put together from two
rows, or whose sound is from another time than its picture, cannot pass."""

from __future__ import annotations

import os
import shutil
import subprocess
import warnings
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay

pytestmark = [
    pytest.mark.filterwarnings("ignore::RuntimeWarning"),
    pytest.mark.filterwarnings("ignore:forebay. files modified"),
]
gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
)
media = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
DEVICES = ["cpu", pytest.param("cuda:0", marks=gpu)]

N, BAD, BATCH = 16, 5, 4
RATE, SECONDS, FPS = 16_000, 4, 16


def _overwrite(b: bytearray, share: float, n: int = 1500) -> bytearray:
    """`b` with `n` bytes from `share` of its length on replaced by noise."""
    at = int(len(b) * share)
    b[at : at + n] = np.random.default_rng(at).bytes(len(b[at : at + n]))
    return b


DAMAGE: dict[str, Callable[[bytearray], bytes | bytearray]] = {
    "noise": lambda b: np.random.default_rng(0).bytes(len(b)),
    "a third": lambda b: _overwrite(b, 0.33),
    "half": lambda b: _overwrite(b, 0.5),
    "two thirds": lambda b: _overwrite(b, 0.67),
    "zeros": lambda b: b[: len(b) // 2] + bytes(1500) + b[len(b) // 2 + 1500 :],
    "truncated": lambda b: b[: len(b) // 2],
    "empty": lambda b: b"",
}


def _hurt(path: Path, how: str) -> None:
    if how == "missing":
        path.unlink()
    else:
        path.write_bytes(DAMAGE[how](bytearray(path.read_bytes())))


def _sound(row: int) -> np.ndarray:
    """A tone of the row's own pitch, louder as time passes."""
    t = np.arange(RATE * SECONDS) / RATE
    return np.asarray(np.sin(2 * np.pi * (300 + 150 * row) * t) * (0.1 + 0.8 * t / SECONDS))


def _write_sound(path: Path, row: int) -> None:
    raw = path.with_suffix(".tmp.wav")
    with wave.open(str(raw), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((_sound(row) * 32767).astype("<i2").tobytes())
    if path.suffix == ".wav":
        raw.rename(path)
        return
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", raw, path], check=True)
    raw.unlink()


def _heard(x: np.ndarray) -> tuple[int, float]:
    """(the row, the time in seconds of the middle) of a stretch of `_sound`."""
    x = x[: len(x) // 2 * 2]
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    row = round((np.argmax(spectrum) * RATE / len(x) - 300) / 150)
    middle = x[len(x) // 4 : -len(x) // 4]
    return row, (np.sqrt(2 * np.mean(middle**2)) - 0.1) / 0.8 * SECONDS


def _write_video(path: Path, row: int) -> None:
    """The left half shows the row and the right half the time, beside a little texture."""
    sound = path.with_suffix(".wav")
    _write_sound(sound, row)
    frames = np.zeros((FPS * SECONDS, 64, 128, 3), np.uint8)
    frames[:, :, :64] = 20 + 14 * row
    frames[:, :, 64:] = (20 + 3 * np.arange(FPS * SECONDS))[:, None, None, None]
    texture = np.random.default_rng(row).integers(0, 9, frames.shape, np.uint8)
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    cmd += ["-s", "128x64", "-r", str(FPS), "-i", "-", "-i", str(sound)]
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "16", "-crf", "20", "-c:a", "aac"]
    subprocess.run([*cmd, str(path)], input=(frames + texture).tobytes(), check=True)
    sound.unlink()


@pytest.fixture(scope="module")
def clean(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str], Path]:
    """The directory of N whole files of a kind, made once."""
    made: dict[str, Path] = {}

    def get(suffix: str) -> Path:
        if suffix not in made:
            d = made[suffix] = tmp_path_factory.mktemp(suffix)
            for row in range(N):
                path = d / f"{row:02}.{suffix}"
                if suffix == "mp4":
                    _write_video(path, row)
                elif suffix == "npy":
                    np.save(path, np.full((40, 64), row, np.float32))
                elif suffix in ("jpg", "png"):
                    noise = np.random.default_rng(row).integers(0, 9, (96, 96, 3), np.uint8)
                    Image.fromarray((noise + 20 + 14 * row).astype(np.uint8)).save(path)
                else:
                    _write_sound(path, row)
        return made[suffix]

    return get


def _host(v: Any) -> Any:
    return v.cpu().numpy() if hasattr(v, "cpu") else v


def _run(pipe: forebay.Pipeline, check: Callable[[dict[str, Any], int], None]) -> int:
    """One epoch, each sample checked against its row; the samples that failed."""
    failures = steps = 0
    for _, b in pipe.epoch(0):
        assert len(b["row"]) == BATCH
        failures += b["failures"]
        steps += 1
        host = {k: _host(v) for k, v in b.items()}
        host = {k: v for k, v in host.items() if np.ndim(v) and len(v) == BATCH}
        for i, row in enumerate(host["row"].reshape(BATCH, -1)[:, 0].tolist()):
            assert row != BAD or not b["failures"]
            check({k: v[i] for k, v in host.items()}, row)
    assert steps == N // BATCH
    return failures


@pytest.fixture
def damaged(
    clean: Callable[[str], Path], tmp_path: Path
) -> Callable[[str, str, bool], forebay.Dataset]:
    """A dataset of a kind of file, of which row BAD is damaged before or after indexing."""

    def make(suffix: str, how: str, before: bool) -> forebay.Dataset:
        files = tmp_path / "files"
        shutil.copytree(clean(suffix), files)
        bad = files / f"{BAD:02}.{suffix}"
        if before:
            _hurt(bad, how)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds = forebay.index.files(
                str(tmp_path / "ds"), str(files / f"*.{suffix}"), column="x"
            ).dataset
        if not before:
            _hurt(bad, how)
        return ds

    return make


def _on(pipe: forebay.Pipeline, device: str, **kw: Any) -> forebay.Pipeline:
    """NumPy batches on the CPU, which needs no torch, or torch's on the GPU."""
    return pipe.to_numpy(**kw) if device == "cpu" else pipe.to_torch(device, **kw)


def _plan(ds: forebay.Dataset, **kw: Any) -> forebay.Plan:
    return forebay.Plan(ds, global_batch_size=BATCH, seed=3, **kw)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("before", [True, False])
@pytest.mark.parametrize("how", [*DAMAGE, "missing"])
@pytest.mark.parametrize("suffix", ["jpg", "png", "npy"])
def test_images_and_arrays(
    damaged: Callable[..., forebay.Dataset], suffix: str, how: str, before: bool, device: str
) -> None:
    if before and how == "missing":
        pytest.skip("a missing file is not indexed")
    if suffix == "npy" and before:
        pytest.skip("indexing reads each array's header, and refuses a damaged one")
    ds = damaged(suffix, how, before)
    if suffix == "npy":
        src: Any = forebay.Tensor("x", dtype=forebay.DType.FLOAT32, shape=(40, 64))
        pipe = forebay.Pipeline(_plan(ds), src)
    else:
        pipe = forebay.Pipeline(_plan(ds), forebay.Image("x")).transform(forebay.Resize((32, 32)))

    def check(s: dict[str, Any], row: int) -> None:
        # (a damaged file that still reads is its own row, with noise in it)
        if row == BAD:
            return
        if suffix == "npy":
            assert (s["x"] == row).all()
        else:
            assert abs(s["x"].mean() - (24 + 14 * row)) < 3

    failures = _run(_on(pipe, device), check)
    # (nothing in an array file tells noise from its values)
    if how in ("truncated", "empty", "missing") or (how == "noise" and suffix != "npy"):
        assert failures == 1


@media
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("how", [*DAMAGE, "missing"])
@pytest.mark.parametrize("suffix", ["flac", "mp3", "ogg", "m4a", "wav"])
def test_audio_is_whole_and_in_time(
    damaged: Callable[..., forebay.Dataset], suffix: str, how: str, device: str
) -> None:
    ds = damaged(suffix, how, False)

    def check(s: dict[str, Any], row: int) -> None:
        x = s["audio"].ravel()[: int(s["length"])]
        assert abs(len(x) / RATE - SECONDS) < 0.15
        for second in (0.5, 1.5, 2.5, 3.5):
            at = int(second * RATE)
            heard, when = _heard(x[at - 1600 : at + 1600])
            if row != BAD:
                assert heard == row and abs(when - second) < 0.25, (row, second, heard, when)

    pipe = forebay.Pipeline(_plan(ds), forebay.Audio("x", rate=RATE))
    failures = _run(_on(pipe, device), check)
    if how in ("noise", "truncated", "empty", "missing") or suffix in ("flac", "ogg"):
        assert failures == 1


@media
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("before", [True, False])
@pytest.mark.parametrize("how", [*DAMAGE, "missing"])
def test_a_clip_s_sound_and_picture_are_of_one_row_and_time(
    damaged: Callable[..., forebay.Dataset], how: str, before: bool, device: str
) -> None:
    if before and how == "missing":
        pytest.skip("a missing file is not indexed")
    ds = damaged("mp4", how, before)
    video = forebay.Video("x", audio=forebay.ClipAudio(rate=RATE, seconds=0.5))
    pipe = forebay.Pipeline(_plan(ds, units=forebay.Clips(frames=8, stride=1)), video).transform(
        forebay.Resize((64, 128))
    )

    def check(s: dict[str, Any], row: int) -> None:
        frames = s["video"].astype(np.float32)
        shown = (frames[:, :, 8:56, 8:56].mean(axis=(1, 2, 3)) - 24) / 14
        assert np.abs(shown - row).max() < 0.5, (row, shown)
        times = (frames[:, :, 8:56, 72:120].mean(axis=(1, 2, 3)) - 24) / 3 / FPS
        assert np.abs(np.diff(times) - 1 / FPS).max() < 0.5 / FPS, (row, times)
        heard, when = _heard(s["audio"].ravel())
        middle = times.mean() + 0.5 / FPS
        assert heard == row and abs(when - middle) < 0.25, (row, heard, when, middle)

    failures = _run(_on(pipe, device), check)
    if how in ("noise", "truncated", "empty", "missing"):
        assert failures == 1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("how", ["missing", "truncated", "empty"])
@pytest.mark.parametrize("on_failure", list(forebay.OnFailure))
def test_tokens(tmp_path: Path, how: str, on_failure: forebay.OnFailure, device: str) -> None:
    """A window's ids, source, row and position are one window's, and a lost shard is not the run's
    end."""
    shard, seq = 4096, 64
    for i in range(6):
        np.save(tmp_path / f"{i}.npy", (np.arange(shard) + i * shard).astype(np.uint16))
    ds = forebay.index.tokens(str(tmp_path / "ds"), str(tmp_path / "*.npy")).dataset
    _hurt(tmp_path / "2.npy", how)
    plan = forebay.Plan(ds, global_batch_size=16, seed=0, units=forebay.TokenWindows(seq))
    pipe = forebay.Pipeline(plan, forebay.Tokens(loss_mask=False))
    pipe = _on(pipe, device, on_failure=on_failure, max_failure_rate=1.0)
    failures = 0
    for _, b in pipe.epoch(0):
        ids = _host(b["tokens"])
        valid = _host(b["valid"]) if "valid" in b else np.ones(len(ids), bool)
        failures += b["failures"]
        for x, row, window, ok in zip(ids, b["row"], b["window"], valid):
            if ok:
                assert x.tolist() == list(range(window * seq, (window + 1) * seq + 1))
                assert row == window * seq // shard != 2
            else:
                assert not x.any()
    # (the shard's windows, and the one that ends in it)
    assert failures == shard // seq + 1
    assert {(s.source, s.stage.value) for s in pipe.failed_samples()} == {("tokens", "read")}


@pytest.mark.parametrize("device", DEVICES)
def test_a_step_that_lost_every_sample_takes_a_whole_batch_nearby(
    clean: Callable[[str], Path], tmp_path: Path, device: str
) -> None:
    shutil.copytree(clean("npy"), tmp_path / "files")
    ds = forebay.index.files(
        str(tmp_path / "ds"), str(tmp_path / "files/*.npy"), column="x"
    ).dataset
    for row in (4, 5, 6, 7, 8, 9, 10, 11):
        (tmp_path / f"files/{row:02}.npy").unlink()
    src = forebay.Tensor("x", dtype=forebay.DType.FLOAT32, shape=(40, 64))
    seen: list[int] = []

    def twice(b: forebay.Batch) -> forebay.Batch:
        seen.append(len(b["row"]))
        return {**b, "twice": 2 * b["x"]}

    def make() -> forebay.Pipeline:
        plan = _plan(ds, shuffle=forebay.Shuffle.NONE)
        return _on(forebay.Pipeline(plan, src).map(twice), device)

    pipe = make()
    rows = []
    for step, b in pipe.epoch(0):
        assert b["x"][:, 0, 0].tolist() == b["row"].tolist() == (b["twice"][:, 0, 0] / 2).tolist()
        assert "valid" not in b
        rows.append((step, b["row"].tolist()))
    first, last = [0, 1, 2, 3], [12, 13, 14, 15]
    assert rows == [(0, first), (1, first), (2, last), (3, last)]
    assert {(s.step, s.row) for s in pipe.failed_samples()} == {(r // 4, r) for r in range(4, 12)}
    # A resumed run takes the same batch.
    again = make()
    again.load_state_dict({**again.state_dict(), "step": 2})
    step, b = next(again.steps())
    assert (step, b["row"].tolist()) == (2, last)


def test_a_run_of_failures_warns_and_then_stops(tmp_path: Path) -> None:
    n = 4000
    with forebay.writer.Writer(str(tmp_path / "ds"), {"x": forebay.writer.Blob()}) as w:
        # From row 2000 on, every fourth sample is damaged.
        good = np.zeros(4, np.float32).tobytes()
        w.write({"x": [b"bad" if i >= 2000 and i % 4 == 0 else good for i in range(n)]})

    def run(**kw: Any) -> int:
        plan = forebay.Plan(
            forebay.Dataset(str(tmp_path / "ds")),
            global_batch_size=8,
            shuffle=forebay.Shuffle.NONE,
        )
        src = forebay.Tensor("x", dtype=forebay.DType.FLOAT32, shape=(4,))
        return sum(1 for _ in forebay.Pipeline(plan, src).to_numpy(**kw).epoch(0))

    with (
        pytest.warns(RuntimeWarning, match=r"of the last [\d,]+ samples failed.*stops above 10%"),
        pytest.raises(forebay.errors.TooManyFailures, match="max_failure_rate=10.00%") as e,
    ):
        run()
    assert 0.1 < e.value.failed / e.value.delivered < 0.11
    assert run(max_failure_rate=1.0) == n // 8
