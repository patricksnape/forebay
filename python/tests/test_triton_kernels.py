"""forebay's Triton kernels: pipelines load the cubin compiled for this GPU; without one, a build
with an embedded baseline falls back to it with a warning, and a build without says so clearly."""

import subprocess
import sys

import pytest


def _cuda():
    torch = pytest.importorskip("torch")
    from forebay import _forebay

    if not (getattr(_forebay, "HAS_CUDA", False) and torch.cuda.is_available()):
        pytest.skip("needs CUDA")
    return _forebay


def test_pipeline_loads_runtime_cubin():
    _forebay = _cuda()
    from forebay.kernels import ensure_compiled

    got = ensure_compiled(0)
    assert got and all(v in ("cached", "compiled") for v in got.values()), (
        got
    )  # (a cubin for this GPU each)
    assert _forebay.triton_kernel_source("image_crop_resize") == "runtime"


def test_without_runtime_cubin_baseline_or_clear_error():
    """No registered cubin (the build-time compile failed or was skipped): the embedded baseline PTX
    with a warning, or (builds without a baseline) a clear error."""
    _cuda()
    code = "from forebay import _forebay; print(_forebay.triton_kernel_source('image_crop_resize'))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    if out.returncode == 0:
        assert out.stdout.strip() == "baseline"
        assert (
            "forebay WARNING: GPU kernel image_crop_resize runs from the prebuilt baseline PTX"
            in out.stderr
        )
    else:
        assert "forebay ERROR: GPU kernel image_crop_resize is unavailable" in out.stderr, (
            out.stderr[-2000:]
        )
