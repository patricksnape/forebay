"""Resume on another number of GPUs: a state saved under one data-parallel layout and loaded under
another continues the same global sequence at the saved step (the rank-local position is used only
under the same layout). GPU: FOREBAY_GPU_TESTS=1 and an NVIDIA GPU."""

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


def _pipe(root, size, rank):
    return (
        fb.Pipeline(
            fb.Plan(fb.Dataset(root), global_batch_size=8, seed=3, world_size=size, rank=rank),
            fb.Image(),
        )
        .transform(fb.RandomResizedCrop(32), fb.HFlip())
        .to_numpy(0, tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2)))
    )


def _rows(p, n, it=None):
    it = it or iter(p)
    out = []
    for i, (step, b) in enumerate(it):
        out.append((step, [int(x) for x in np.asarray(b["row"])]))
        if i == n - 1:
            break
    it.close()
    return out


def test_resume_on_another_world_size(tmp_path):
    root = _folder(tmp_path)
    one = _pipe(root, 1, 0)
    _rows(one, 2)
    state = one.state_dict()
    assert {"step", "position", "ranks", "rank"} <= set(state) and state["ranks"] == 1
    for r in range(2):
        moved = _pipe(root, 2, r)
        # Saved on 1 GPU, loaded on 2.
        moved.load_state_dict(state)
        ref = _pipe(root, 2, r)
        assert _rows(moved, 2) == _rows(ref, 2, ref.steps(start_step=state["step"]))
    same = _pipe(root, 1, 0)
    same.load_state_dict(state)
    ref = _pipe(root, 1, 0)
    assert _rows(same, 2) == _rows(ref, 2, ref.steps(start_step=state["step"]))
