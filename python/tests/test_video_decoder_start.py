"""A video decoder that cannot start (its device memory) stops the lane with the reason, not a bare
stop or a lane running on fewer decoders. GPU: FOREBAY_GPU_TESTS=1, an NVIDIA GPU and ffmpeg."""

import os
import shutil
import subprocess

import pytest

import forebay as fb
from forebay import _forebay

pytestmark = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1"
    or not _forebay.HAS_CUDA
    or not shutil.which("ffmpeg"),
    reason="needs FOREBAY_GPU_TESTS=1, an NVIDIA GPU and ffmpeg",
)


def test_a_session_without_device_memory_reports_why(tmp_path):
    v = tmp_path / "0.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=2:size=64x48:rate=10",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(v),
        ],
        check=True,
    )
    fb.index.table(
        str(tmp_path / "ds"),
        {"media": [str(v)], "label": [0]},
        file_columns={"media": fb.index.File()},
    )
    # (a clip of 600 frames at 4096^2: each session's zero clip alone is 28 GiB)
    pipe = fb.Pipeline(
        fb.Plan(
            fb.Dataset(str(tmp_path / "ds")),
            global_batch_size=1,
            seed=0,
            units=fb.Clips(frames=600, fps=10),
        ),
        fb.Video(decode=fb.VideoDecode.NVDEC),
    ).transform(fb.Resize((4096, 4096)))
    it = iter(pipe.to_torch("cuda:0"))
    with pytest.raises(RuntimeError, match="NVDEC thread failed: allocating its .* zero clip"):
        next(it)
    it.close()
