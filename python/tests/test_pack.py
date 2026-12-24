"""Image packs (fb.writer.build_pack / fb.Pack) iterate through the image lane. GPU:
FOREBAY_GPU_TESTS=1 and an NVIDIA GPU."""

import os

import numpy as np
import pytest

import forebay as fb
from forebay import _forebay
from test_dlpack import _folder

pytestmark = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1" or not _forebay.HAS_CUDA,
    reason="needs FOREBAY_GPU_TESTS=1 and an NVIDIA platform (not macOS)",
)


def test_pack_iterates(tmp_path):
    # tmp_path/img/a/*.jpg (an ImageFolder tree).
    _folder(tmp_path)
    n = fb.writer.build_pack(str(tmp_path / "pack"), str(tmp_path / "img"))
    assert n == 40
    p = (
        fb.Pipeline(
            fb.Plan(fb.Pack(str(tmp_path / "pack")), global_batch_size=8, seed=0),
            fb.Image(),
            fb.Fields("label"),
        )
        .transform(fb.RandomResizedCrop(32), fb.HFlip())
        .to_numpy(0, tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2)))
    )
    it = p.steps()
    seen = []
    for i, (_, b) in enumerate(it):
        assert b["image"].shape == (8, 3, 32, 32) and b["image"].any()
        # Replayed from each image's header: a pack records no sizes.
        crop = np.asarray(b["crop"])
        # One class directory: class 0.
        assert b["label"].tolist() == [0] * 8
        assert np.isfinite(crop).all() and (crop[:, 2:] > 0).all()
        seen += [int(r) for r in np.asarray(b["row"])]
        if i == 4:
            break
    it.close()
    assert sorted(seen) == list(range(40))
