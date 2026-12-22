"""The video lane's CPU codecs beyond H.264 / HEVC / AV1: MPEG-4 Part 2 (mp4), VP9 (webm and mp4)
and VP8 (webm).

Every delivered frame is compared with FFmpeg's own decode of the same file and frame, converted
with swscale's BT.601 limited-range bilinear maths (the lane's conversion; at most one level apart).
The pipelines: on the CPU, and on a CUDA device with `AUTO` (NVDEC beside CPU threads: these codecs
go to the CPU threads) and with `CPU`. `decode=NVDEC` raises at the first clip NVDEC does not
decode, naming the codec."""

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

pytestmark = [
    pytest.mark.skipif(not hasattr(_forebay, "VideoLane"), reason="needs forebay's engine"),
    pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg"),
]
gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1" or not _forebay.HAS_CUDA,
    reason="needs FOREBAY_GPU_TESTS=1 and an NVIDIA GPU",
)

H, W, FPS, SECONDS = 72, 96, 16, 3

#: name -> (file extension, encoder options): `testsrc2` with a keyframe every 16 frames.
ENCODINGS: dict[str, tuple[str, list[str]]] = {
    "mpeg4": ("mp4", ["-c:v", "mpeg4", "-q:v", "4"]),
    "mpeg4_bframes": ("mp4", ["-c:v", "mpeg4", "-q:v", "4", "-bf", "2"]),
    "vp9_webm": (
        "webm",
        [
            "-c:v",
            "libvpx-vp9",
            "-b:v",
            "0",
            "-crf",
            "40",
            "-deadline",
            "realtime",
            "-cpu-used",
            "8",
        ],
    ),
    "vp9_mp4": (
        "mp4",
        [
            "-c:v",
            "libvpx-vp9",
            "-b:v",
            "0",
            "-crf",
            "40",
            "-deadline",
            "realtime",
            "-cpu-used",
            "8",
        ],
    ),
    "vp8_webm": (
        "webm",
        ["-c:v", "libvpx", "-b:v", "400k", "-deadline", "realtime", "-cpu-used", "8"],
    ),
}
#: The codec each encoding's index records.
CODEC = {
    "mpeg4": "mpeg4",
    "mpeg4_bframes": "mpeg4",
    "vp9_webm": "vp9",
    "vp9_mp4": "vp9",
    "vp8_webm": "vp8",
}


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def _reference(path: str) -> np.ndarray:
    """Every frame of `path` in display order, decoded by FFmpeg and converted to RGB
    [N, H, W, 3]."""
    out = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            path,
            "-fps_mode",
            "passthrough",
            "-vf",
            "scale=in_range=tv:in_color_matrix=bt601:flags=bilinear+accurate_rnd+full_chroma_int,format=rgb24",
            "-f",
            "rawvideo",
            "-",
        ],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(out, np.uint8).reshape(-1, H, W, 3)


@pytest.fixture(scope="module")
def videos(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """One dataset per encoding (two videos each), and one of every encoding plus an H.264 video."""
    d = tmp_path_factory.mktemp("codecs")
    paths: dict[str, list[str]] = {}
    for name, (ext, enc) in ENCODINGS.items():
        paths[name] = []
        for k, src in enumerate(("testsrc2", "smptebars")):
            p = str(d / f"{name}_{k}.{ext}")
            _ffmpeg(
                "-f",
                "lavfi",
                "-i",
                f"{src}=duration={SECONDS}:size={W}x{H}:rate={FPS}",
                *enc,
                "-g",
                "16",
                "-pix_fmt",
                "yuv420p",
                p,
            )
            paths[name].append(p)
    h264 = str(d / "h264.mp4")
    _ffmpeg(
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=duration={SECONDS}:size={W}x{H}:rate={FPS}",
        "-c:v",
        "libx264",
        "-g",
        "16",
        "-pix_fmt",
        "yuv420p",
        h264,
    )
    sets = {}
    for name, ps in paths.items():
        sets[name] = str(d / f"ds_{name}")
        forebay.index.table(sets[name], {"media": ps}, file_columns={"media": forebay.index.File()})
    mixed = [h264] + [ps[0] for ps in paths.values()]
    sets["mixed"] = str(d / "ds_mixed")
    forebay.index.table(
        sets["mixed"], {"media": mixed}, file_columns={"media": forebay.index.File()}
    )
    paths["mixed"] = mixed
    return {
        "sets": sets,
        "paths": paths,
        "refs": {p: _reference(p) for ps in paths.values() for p in ps},
    }


def _pipe(ds: str, n: int, device: int | None = None, **kw: Any) -> Any:
    plan = forebay.Plan(
        forebay.Dataset(ds),
        global_batch_size=n,
        seed=1,
        shuffle=forebay.Shuffle.NONE,
        units=forebay.Clips(frames=6, fps=8),
    )
    p = forebay.Pipeline(plan, forebay.Video(**kw)).transform(forebay.Resize((H, W)))
    return p.to_numpy() if device is None else p.to_numpy(device)


def _host(x: Any) -> np.ndarray:
    return np.asarray(x.cpu().numpy() if hasattr(x, "cpu") else x)


def _check(videos: dict[str, Any], name: str, device: int | None, **kw: Any) -> None:
    paths = videos["paths"][name]
    pipe = _pipe(videos["sets"][name], len(paths), device, **kw)
    it = iter(pipe.epoch(0))
    _, b = next(it)
    it.close()
    assert int(b["failures"]) == 0
    v, frames, rows = _host(b["video"]), _host(b["frame"]), _host(b["row"])
    assert v.shape == (len(paths), 6, 3, H, W)
    worst, differing, total = 0, 0, 0
    for i, r in enumerate(rows.tolist()):
        ref = videos["refs"][paths[r]]
        assert (np.diff(frames[i]) == FPS // 8).all(), frames[i]
        for k, f in enumerate(frames[i].tolist()):
            d = np.abs(v[i, k].transpose(1, 2, 0).astype(np.int16) - ref[f].astype(np.int16))
            worst, differing, total = (
                max(worst, int(d.max())),
                differing + int((d > 0).sum()),
                total + d.size,
            )
    assert worst <= 1 and differing / total < 0.01, (name, device, worst, differing / total)


def test_the_index_records_the_codec(videos: dict[str, Any]) -> None:
    for name in ENCODINGS:
        assert {_forebay.ingest(p)[1]["video_codec"] for p in videos["paths"][name]} == {
            CODEC[name]
        }, name


@pytest.mark.parametrize("name", list(ENCODINGS))
def test_cpu_decode_matches_ffmpeg(videos: dict[str, Any], name: str) -> None:
    _check(videos, name, None)


@gpu
@pytest.mark.parametrize("decode", [forebay.VideoDecode.AUTO, forebay.VideoDecode.CPU])
@pytest.mark.parametrize("name", [*ENCODINGS, "mixed"])
def test_cuda_pipelines_match_ffmpeg(
    videos: dict[str, Any], name: str, decode: forebay.VideoDecode
) -> None:
    # AUTO on a GPU: NVDEC leaves these codecs to the CPU threads that share its queue.
    _check(videos, name, 0, decode=decode)


@gpu
def test_nvdec_alone_names_the_codec_it_does_not_decode(videos: dict[str, Any]) -> None:
    pipe = _pipe(videos["sets"]["mpeg4"], 2, 0, decode=forebay.VideoDecode.NVDEC)
    with pytest.raises(
        RuntimeError,
        match=r"MPEG-4 Part 2 video, which this GPU's NVDEC does not decode.*"
        r"VideoDecode\.CPU.*forebay\.writer\.Video",
    ):
        for _ in pipe.epoch(0):
            pass


def test_a_codec_forebay_does_not_decode(videos: dict[str, Any], tmp_path: Path) -> None:
    p = str(tmp_path / "mjpeg.mkv")
    _ffmpeg("-f", "lavfi", "-i", f"testsrc2=duration=1:size={W}x{H}:rate={FPS}", "-c:v", "mjpeg", p)
    assert _forebay.ingest(p)[1]["video_codec"] == "other"
    files = {"media": forebay.index.File()}
    with pytest.raises(ValueError, match="none of its 1 videos can be decoded.*a video codec"):
        forebay.index.table(str(tmp_path / "one"), {"media": [p]}, file_columns=files)
    good, ds = videos["paths"]["mpeg4"][0], str(tmp_path / "two")
    with pytest.warns(UserWarning, match="1 of 2 videos.*a video codec other than"):
        forebay.index.table(ds, {"media": [good, p]}, file_columns=files)
    pipe = _pipe(ds, 2)
    with pytest.warns(RuntimeWarning, match="failed"):
        _, b = next(iter(pipe.epoch(0)))
    assert int(b["failures"]) == 1
    assert "convert it (ffmpeg" in str(pipe.failed_samples()[0])
