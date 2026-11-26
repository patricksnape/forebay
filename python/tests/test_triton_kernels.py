"""forebay's Triton kernels: the embedded baseline PTX is current, and pipelines load the cubin
compiled for this GPU (the baseline only as a fallback)."""
import json
import os

import pytest

from forebay.kernels.aot import KERNELS, source_sha256

# (The repo's checked-in baseline, next to these tests: the installed package does not carry it.)
BASELINE_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "crates", "forebay-cuda", "src", "kernels", "triton")


@pytest.mark.parametrize("name", list(KERNELS))
def test_embedded_baseline_is_current(name):
    meta = json.load(open(os.path.join(BASELINE_DIR, f"{name}.json")))
    assert meta["source_sha256"] == source_sha256(name), (
        f"{name}: the embedded PTX is stale; run python -m forebay.kernels.aot --baseline")
    assert meta["arch"] == 75 and meta["params"] >= meta["user_params"]


def test_pipeline_loads_runtime_cubin():
    torch = pytest.importorskip("torch")
    from forebay import _forebay

    if not (getattr(_forebay, "HAS_CUDA", False) and torch.cuda.is_available()):
        pytest.skip("needs CUDA")
    from forebay.kernels import ensure_compiled

    got = ensure_compiled(0)
    assert got and all(v == "runtime" for v in got.values()), got
    assert _forebay.triton_kernel_source("crop_resize") == "runtime"


def test_fallback_to_baseline_warns_loudly():
    """Without a registered cubin (the build-time compile failed or was skipped) the embedded PTX
    serves, with a warning on stderr."""
    import subprocess
    import sys

    torch = pytest.importorskip("torch")
    from forebay import _forebay

    if not (getattr(_forebay, "HAS_CUDA", False) and torch.cuda.is_available()):
        pytest.skip("needs CUDA")
    code = "from forebay import _forebay; print(_forebay.triton_kernel_source('crop_resize'))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "baseline"
    assert "forebay WARNING: GPU kernel crop_resize runs from the prebuilt baseline PTX" in out.stderr
