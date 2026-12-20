"""Pipeline.ceiling: the IO-free limit, measured by cycling real batches. GPU: FOREBAY_GPU_TESTS=1 and an NVIDIA GPU."""
import os

import pytest

import forebay as fb
from forebay import _forebay
from test_dlpack import _folder

pytestmark = pytest.mark.skipif(os.environ.get("FOREBAY_GPU_TESTS") != "1" or not _forebay.HAS_CUDA,
                                reason="needs FOREBAY_GPU_TESTS=1 and an NVIDIA platform (not macOS)")


def test_ceiling(tmp_path):
    pytest.importorskip("torch")
    root = _folder(tmp_path)
    pipe = (fb.Pipeline(fb.Plan(fb.Dataset(root), global_batch_size=8, seed=1), fb.Image())
            .transform(fb.RandomResizedCrop(48), fb.HFlip()).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2))))
    c = pipe.ceiling(steps=5, warmup=1)
    assert c["samples_per_s"] > 0 and c["step_ms"] > 0 and c["batch"] == 8
    seen = []
    c = pipe.ceiling(step=lambda b: seen.append(b["image"].shape), steps=3, warmup=1)
    assert c["with_step"] and seen and tuple(seen[0]) == (8, 3, 48, 48)
