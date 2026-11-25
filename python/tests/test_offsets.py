import numpy as np

from forebay.offsets import bounds, gather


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
