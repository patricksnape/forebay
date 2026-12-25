"""Videos as phones, old containers and professional cameras write them.

Rotated videos come out upright, on every decoder. Files forebay cannot read or decode are named
when a dataset is indexed, and do not stop the others."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay
from forebay import _forebay

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1" or not _forebay.HAS_CUDA,
    reason="needs FOREBAY_GPU_TESTS=1 and an NVIDIA GPU",
)

W, H, FPS = 96, 72, 16
# Off centre, and inside the video whichever way it is turned.
BOX = (6, 10, 42, 54)
H264 = ["-c:v", "libx264", "-g", "16", "-pix_fmt", "yuv420p"]


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def _video(path: Path, *encoder: str, size: tuple[int, int] = (W, H)) -> str:
    source = f"testsrc2=duration=2:size={size[0]}x{size[1]}:rate={FPS}"
    _ffmpeg("-f", "lavfi", "-i", source, *(encoder or H264), str(path))
    return str(path)


def _index(d: Path, paths: list[str]) -> forebay.Dataset:
    """The videos, each with a crop `box`."""
    box = {f"box_{k}": [v] * len(paths) for k, v in zip(("x0", "y0", "x1", "y1"), BOX)}
    files = {"media": forebay.index.File()}
    return forebay.index.table(str(d), {"media": paths, **box}, file_columns=files).dataset


def _pipe(
    ds: forebay.Dataset, n: int, *ops: Any, box: str | None = None, **kw: Any
) -> forebay.Pipeline:
    clips = forebay.Clips(frames=4, stride=2)
    plan = forebay.Plan(ds, global_batch_size=n, seed=3, shuffle=forebay.Shuffle.NONE, units=clips)
    crop = () if box is None else (forebay.CropBox(box),)
    return forebay.Pipeline(plan, forebay.Video(**kw)).transform(*crop, *ops)


def _first(pipe: forebay.Pipeline) -> dict[str, Any]:
    it = pipe.steps()
    _, b = next(it)
    it.close()
    assert int(b["failures"]) == 0
    return {k: np.asarray(v.cpu() if hasattr(v, "cpu") else v) for k, v in b.items()}


def _upright(path: str, w: int, h: int) -> np.ndarray:
    """Every frame as FFmpeg shows it, which turns the frames, in RGB."""
    scale = "scale=in_range=tv:in_color_matrix=bt601:flags=bilinear+accurate_rnd+full_chroma_int"
    out = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-i", path, "-fps_mode", "passthrough"]
        + ["-vf", f"{scale},format=rgb24", "-f", "rawvideo", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(out, np.uint8).reshape(-1, h, w, 3)


@pytest.fixture(scope="module")
def turned(tmp_path_factory: pytest.TempPathFactory) -> dict[int, tuple[forebay.Dataset, str]]:
    """One video stored as it is and with each quarter turn in its display matrix."""
    d = tmp_path_factory.mktemp("turned")
    stored = _video(d / "stored.mp4")
    out = {}
    for degrees in (0, 90, 180, 270):
        p = str(d / f"turned{degrees}.mp4")
        _ffmpeg("-display_rotation", str(degrees), "-i", stored, "-c", "copy", p)
        out[degrees] = (_index(d / f"ds{degrees}", [p]), p)
    return out


DECODERS = [
    pytest.param(None, {}, id="cpu"),
    pytest.param("cuda:0", {"decode": forebay.VideoDecode.NVDEC}, marks=gpu, id="nvdec"),
    pytest.param("cuda:0", {"decode": forebay.VideoDecode.CPU}, marks=gpu, id="cpu-to-cuda"),
]


def _to(pipe: forebay.Pipeline, device: str | None) -> forebay.Pipeline:
    return pipe.to_numpy() if device is None else pipe.to_torch(device)


@pytest.mark.parametrize("degrees", [0, 90, 180, 270])
@pytest.mark.parametrize(("device", "decode"), DECODERS)
def test_rotated_videos_come_out_upright(
    turned: dict[int, tuple[forebay.Dataset, str]],
    degrees: int,
    device: str | None,
    decode: dict[str, Any],
) -> None:
    ds, path = turned[degrees]
    w, h = (H, W) if degrees % 180 else (W, H)
    facts = forebay.attributes(ds)
    assert (int(facts["width"][0]), int(facts["height"][0])) == (w, h)
    b = _first(_to(_pipe(ds, 1, forebay.Resize((h, w)), **decode), device))
    want = _upright(path, w, h)[b["frame"][0]].transpose(0, 3, 1, 2)
    off = np.abs(b["video"][0].astype(np.int16) - want.astype(np.int16))
    assert off.max() <= 2 and (off > 1).mean() < 0.01, (off.max(), (off > 1).mean())


@pytest.mark.parametrize(("device", "decode"), DECODERS[1:])
def test_crops_of_rotated_videos_match_the_cpu(
    turned: dict[int, tuple[forebay.Dataset, str]], device: str, decode: dict[str, Any]
) -> None:
    for degrees in (90, 180, 270):
        ds = turned[degrees][0]
        size = forebay.Resize((40, 32))
        host = _first(_pipe(ds, 1, size, box="box").to_numpy())
        card = _first(_to(_pipe(ds, 1, size, box="box", **decode), device))
        off = np.abs(host["video"].astype(np.int16) - card["video"].astype(np.int16))
        assert off.max() <= 2, (degrees, off.max())


@gpu
def test_the_gpu_pool_keeps_the_turn(turned: dict[int, tuple[forebay.Dataset, str]]) -> None:
    ds = turned[90][0]
    pooled = _pipe(ds, 1, forebay.Resize((W, H))).to_torch(
        "cuda:0", tuning=forebay.Tuning(video=forebay.tuning.Video(gpu_pool_mb=64))
    )
    plain = _pipe(ds, 1, forebay.Resize((W, H))).to_torch("cuda:0")
    for (step, a), (_, b) in zip(pooled.steps(), plain.steps()):
        assert np.array_equal(a["video"].cpu().numpy(), b["video"].cpu().numpy())
        if step == 3:
            break


@gpu
def test_what_nvdec_refuses_goes_to_the_cpu(tmp_path: Path) -> None:
    """H.264 4:4:4, and HEVC smaller than NVDEC takes, beside a plain video."""
    paths = [
        _video(tmp_path / "plain.mp4"),
        _video(tmp_path / "c444.mp4", "-c:v", "libx264", "-pix_fmt", "yuv444p"),
        _video(tmp_path / "small.mp4", "-c:v", "libx265", "-x265-params", "log-level=none"),
    ]
    ds = _index(tmp_path / "ds", paths)
    size = forebay.Resize((H, W))
    host = _first(_pipe(ds, 3, size).to_numpy())
    for _ in range(3):
        both = _first(_pipe(ds, 3, size, decode=forebay.VideoDecode.HYBRID).to_torch("cuda:0"))
        assert both["row"].tolist() == host["row"].tolist()
        assert np.abs(both["video"].astype(np.int16) - host["video"].astype(np.int16)).max() <= 2


def test_bad_videos_are_named_and_the_rest_indexed(tmp_path: Path) -> None:
    good = [_video(tmp_path / f"good{i}.mp4") for i in range(3)]
    cut = tmp_path / "cut.mp4"
    cut.write_bytes(Path(good[0]).read_bytes()[:2000])
    ten = _video(tmp_path / "ten.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p10le")
    stream = _video(tmp_path / "stream.ts")
    with pytest.warns(UserWarning, match=r"3 of 6 videos in column 'media'") as seen:
        ds = _index(tmp_path / "ds", [*good, str(cut), ten, stream])
    text = str(seen[0].message)
    assert "cut.mp4" in text and "10-bit video" in text
    # (MPEG-TS splits its packets, so no byte range of the file holds one)
    assert "packets of its mpegts container cannot be read in place" in text
    frames = forebay.attributes(ds)["frames"]
    assert [int(n) for n in frames] == [32, 32, 32, 0, 32, 0]
    pipe = _pipe(ds, 6, forebay.Resize((H, W))).to_numpy(on_failure=forebay.OnFailure.ZERO)
    with pytest.warns(RuntimeWarning, match="failed"):
        _, b = next(pipe.steps())
    valid = dict(zip(np.asarray(b["row"]).tolist(), np.asarray(b["valid"]).tolist()))
    assert valid == {0: True, 1: True, 2: True, 3: False, 4: False, 5: False}
    reasons = " ".join(str(f) for f in pipe.failed_samples())
    assert "no media index" in reasons and "10-bit" in reasons


def test_a_column_without_one_good_video_raises(tmp_path: Path) -> None:
    ten = _video(tmp_path / "ten.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p10le")
    with pytest.raises(ValueError, match=r"none of its 1 videos can be decoded.*10-bit video"):
        _index(tmp_path / "ds", [ten])


def test_avi_without_a_display_order_is_refused(tmp_path: Path) -> None:
    ordered = _video(tmp_path / "ordered.avi", "-c:v", "mpeg4", "-q:v", "4")
    mixed = _video(tmp_path / "mixed.avi", "-c:v", "mpeg4", "-q:v", "4", "-bf", "2")
    _forebay.ingest(ordered)
    with pytest.raises(RuntimeError, match="records no display order for its B-frames"):
        _forebay.ingest(mixed)
