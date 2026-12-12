"""Video re-encodes (forebay-encode): NVENC in-process and x264 in the ffmpeg program give the same keyframe grid,
size and audio, and a primed dataset that re-encodes with either verifies against its source.
GPU: FOREBAY_GPU_TESTS=1, an NVIDIA GPU and ffmpeg with libx264."""
import os
import shutil
import subprocess

import pytest

import forebay as fb
from forebay import _forebay

pytestmark = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1" or not _forebay.HAS_CUDA or not shutil.which("ffmpeg"),
    reason="needs FOREBAY_GPU_TESTS=1, an NVIDIA GPU and ffmpeg")

ENCODERS = [fb.options.Encoder.X264, fb.options.Encoder.NVENC]


def _clip(path, hue=0, seconds=2):
    """MPEG-4 Part 2 video at 25 fps (as 300-VW's raw videos) with AAC audio."""
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    f"testsrc2=size=320x240:rate=25:duration={seconds},hue=h={hue}", "-f", "lavfi", "-i",
                    f"sine=frequency=440:duration={seconds}", "-c:v", "mpeg4", "-q:v", "3", "-c:a", "aac",
                    "-shortest", path], check=True)


@pytest.mark.parametrize("encoder", ENCODERS)
def test_encode_video_keyframe_grid(tmp_path, encoder):
    from forebay.tools.ingest_video import encode_video

    src, dst = str(tmp_path / "src.mp4"), str(tmp_path / "out.mp4")
    _clip(src)
    encode_video(src, dst, gop=0.5, short_side=160, encoder=encoder)
    _, stats = _forebay.ingest(dst)
    assert (stats["width"], stats["height"], stats["video_codec"]) == (214, 160, "h264")
    assert stats["frames"] == 50
    # The first frame at or after each multiple of the GOP (25 fps: 0.5 s falls between frames 0.48 and 0.52).
    assert [round(t, 3) for t in stats["keyframe_times"]] == [0.0, 0.52, 1.0, 1.52]
    assert stats["audio_codec"] == "aac"


def test_encode_video_errors(tmp_path):
    from forebay.tools.ingest_video import encode_video

    src = str(tmp_path / "src.mp4")
    _clip(src, seconds=1)
    with pytest.raises(RuntimeError, match="no-such-ffmpeg"):
        encode_video(src, str(tmp_path / "x.mp4"), gop=0.5, ffmpeg="no-such-ffmpeg")
    with pytest.raises(RuntimeError, match="missing.mp4"):
        encode_video(str(tmp_path / "missing.mp4"), str(tmp_path / "y.mp4"), gop=0.5, encoder=fb.options.Encoder.NVENC)


@pytest.mark.parametrize("encoder", ENCODERS)
def test_prime_reencode_verifies(tmp_path, encoder):
    from forebay.tools import ingest_video

    os.makedirs(tmp_path / "videos")
    for i in range(3):
        _clip(str(tmp_path / "videos" / f"{i}.mp4"), hue=40 * i)
    ds = str(tmp_path / "ds.lance")
    ingest_video.main([ds, str(tmp_path / "videos"), "--seed", "-1"])
    rep = fb.prime(ds, str(tmp_path / "primed"),
                  transcode={"media": fb.writer.Video(gop=0.5, encoder=encoder)}, verify=3)
    v = rep.verify["media"]
    assert v["ok"] and v["mode"] == "psnr" and v["rows"] == 3, v
