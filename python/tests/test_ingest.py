import shutil
import subprocess

import pytest

import forebay._forebay as fb


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg/ffprobe")
def test_ingest_mp4_with_audio(tmp_path):
    p = tmp_path / "a.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=25",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            "-t",
            "2",
            "-c:v",
            "libx264",
            "-g",
            "25",
            "-c:a",
            "aac",
            str(p),
        ],
        check=True,
    )
    index, s = fb.ingest(str(p))
    assert index[:4] == b"FBIX"
    assert s["video_codec"] == "h264" and s["width"] == 160 and s["frames"] == 50
    assert s["audio_codec"] == "aac" and s["audio_rate"] == 48000
    assert len(s["keyframe_times"]) == 2
