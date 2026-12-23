"""fb.capabilities() / fb.gpu_available() / forebay info: what the install can do. The GPU part
needs FOREBAY_GPU_TESTS=1."""

import os
import subprocess
import sys
import tempfile

import pytest

import forebay as fb
from forebay import _forebay

gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1" or not _forebay.HAS_CUDA,
    reason="needs FOREBAY_GPU_TESTS=1 and an NVIDIA platform (not macOS)",
)


def test_no_visible_gpu():
    code = (
        "import forebay as fb; c = fb.capabilities(); "
        "print(fb.gpu_available(), c.gpu, len(c.gpus), c.problems)"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        cwd=tempfile.gettempdir(),
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("False False 0 ("), r.stdout


@gpu
def test_gpu_reported():
    c = fb.capabilities()
    assert fb.gpu_available() and c.gpu and c.nvidia and c.driver and c.cores >= 1
    g = c.gpus[0]
    assert (
        g.index == 0
        and g.name
        and g.memory_gb > 0
        and g.supported == (g.compute_capability >= (7, 5))
    )
    assert (
        fb.Jpeg.CPU in g.jpeg
        and fb.Decompress.CPU in g.decompress
        and fb.VideoDecode.CPU in g.video
    )
    assert "GPU 0:" in str(c) and set(c.optional) == {"torch", "jax", "pyarrow", "triton", "ffmpeg"}


def test_the_info_command_prints_the_report():
    r = subprocess.run(
        [sys.executable, "-m", "forebay", "info"],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tempfile.gettempdir(),
    )
    assert r.returncode == 0 and r.stdout.startswith("forebay ") and "optional:" in r.stdout, (
        r.stderr
    )


def test_nvdec_engines_from_the_model():
    from forebay.capabilities import nvdec_engines

    assert nvdec_engines("NVIDIA A100-SXM4-80GB") == 5
    assert nvdec_engines("NVIDIA H100 80GB HBM3") == 7
    assert nvdec_engines("NVIDIA L40S") == 3 and nvdec_engines("NVIDIA L4") == 4
    assert nvdec_engines("NVIDIA GeForce RTX 2060 SUPER") == 1
