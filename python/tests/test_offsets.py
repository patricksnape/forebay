import numpy as np

from forebay._offsets import bounds, gather


def test_gather_clamps_to_the_episode_and_marks_padding():
    groups = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    vals = np.arange(9)[:, None] * 10.0
    s, e = bounds(groups)
    v, pad = gather(vals, [0, 4, 6], [-1, 0, 1, 2], s, e)
    # anchor 0 (episode 0 rows 0-2): -1 clamps to row 0 (padded), +2 -> row 2.
    assert v[0, :, 0].tolist() == [0, 0, 10, 20] and pad[0].tolist() == [True, False, False, False]
    # anchor 4 (episode 1 rows 3-4): +1, +2 clamp to row 4.
    assert v[1, :, 0].tolist() == [30, 40, 40, 40] and pad[1].tolist() == [False, False, True, True]
    assert v[2, :, 0].tolist() == [50, 60, 70, 80] and not pad[2].any()


def test_stage_host_and_gpu_agree():
    """The stage's GPU outputs (gathered on the host, uploaded on the stage's stream) equal its
    NumPy outputs, and a pickled copy builds its own gather."""
    import os
    import pickle

    import pytest

    from forebay import _forebay
    from forebay._offsets import Offsets

    groups = np.repeat(np.arange(20), 7)
    vals = np.random.default_rng(0).standard_normal((len(groups), 3, 2)).astype(np.float32)
    st = Offsets(vals, deltas=[-2, 0, 1, 5], groups=groups)
    anchors = np.array([0, 6, 7, 70, 139], np.int64)
    host = st({"unit": anchors})
    want_v, want_pad = gather(vals, anchors, [-2, 0, 1, 5], *bounds(groups))
    assert np.array_equal(host["offsets"], want_v) and np.array_equal(
        host["offsets_is_pad"], want_pad
    )
    assert host["offsets"].shape == (5, 4, 3, 2) and host["offsets_is_pad"].dtype == np.bool_
    copy = pickle.loads(pickle.dumps(st))
    assert np.array_equal(copy({"unit": anchors})["offsets"], want_v)
    if os.environ.get("FOREBAY_GPU_TESTS") != "1" or not _forebay.HAS_CUDA:
        pytest.skip("GPU half: FOREBAY_GPU_TESTS=1")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    like = torch.zeros(1, device="cuda")
    # Uploads reuse pinned staging once their copies finished.
    for _ in range(3):
        gpu = st({"unit": anchors, "x": like})
        assert gpu["offsets"].device.type == "cuda" and gpu["offsets_is_pad"].dtype == torch.bool
        assert np.array_equal(gpu["offsets"].cpu().numpy(), want_v)
        assert np.array_equal(gpu["offsets_is_pad"].cpu().numpy(), want_pad)


def test_gathered_arrays_are_writable():
    v, pad = gather(np.arange(6.0).reshape(3, 2), [1], [0, 1], *bounds(np.zeros(3)))
    assert v.flags.writeable and pad.flags.writeable
