"""Smoke test of an installed release wheel on a machine without a GPU, torch or JAX (CI runners).

    python ci/release/smoke.py      # run from outside the repository (so the source tree does not shadow it)

Imports forebay (with torch and JAX unimportable), checks the build flavour for the platform, indexes a few
files and plans a pipeline (plan view: no GPU needed); iterates it too where a GPU is present."""
from __future__ import annotations

import os
import sys
import tempfile

sys.modules["torch"] = None  # type: ignore[assignment]  # (NumPy is the only mandatory dependency)
sys.modules["jax"] = None  # type: ignore[assignment]

import numpy as np  # noqa: E402

import forebay as fb  # noqa: E402
from forebay import _forebay  # noqa: E402
from forebay.tools.index_files import File, index_table  # noqa: E402

linux = sys.platform.startswith("linux")
print("forebay", fb.__version__, "CUDA build" if _forebay.HAS_CUDA else "CPU build", "on", sys.platform)
assert _forebay.HAS_CUDA == linux, "Linux wheels are the CUDA build; others are CPU builds"

with tempfile.TemporaryDirectory() as d:
    rows = []
    for i in range(32):
        p = os.path.join(d, f"{i}.bin")
        with open(p, "wb") as f:
            f.write(bytes([i]) * 16)
        rows.append({"blob": p, "label": i % 4})
    index_table(os.path.join(d, "ds"), rows, files={"blob": File()})
    pipe = fb.Pipeline(fb.Plan(fb.Dataset(os.path.join(d, "ds")), batch=8, seed=0, shuffle=fb.Runs(4))).python(
        lambda s: {"v": np.frombuffer(s["blob"], np.uint8)[:1].copy()}, threads=2).to_numpy(0)
    view = pipe.plan_view(steps=4)
    assert len(view.sql("SELECT * FROM samples")) == 32
    try:
        gpu = _forebay.HAS_CUDA and _forebay.cuda_driver_present() and _forebay.cuda_synchronize(0) is None
    except RuntimeError:  # (a driver but no device)
        gpu = False
    if _forebay.HAS_CUDA and not _forebay.cuda_driver_present():
        # Without a driver a GPU lane fails with a clear error (not a crash or a panic).
        try:
            next(iter(fb.Pipeline(fb.Plan(fb.Dataset(os.path.join(d, "ds")), batch=8)).image(size=32).to_numpy(0)))
        except RuntimeError as e:
            assert "no NVIDIA driver found" in str(e), e
        else:
            raise AssertionError("a GPU lane ran without a driver")
    if gpu:
        it = iter(pipe)
        for step, b in it:
            assert sorted(int(v[0]) for v in b["v"]) == sorted(int(r) for r in b["row"])
            if step == 3:
                break
        it.close()
print("ok", "(iterated on the GPU)" if gpu else "(planned only: no GPU)")
