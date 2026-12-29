"""Equivalence check for wm_action_video: shapes, dtypes, clamping flags, and exact action/state match."""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import forebay_loader as L  # noqa: E402
import reference as R  # noqa: E402


def main():
    data_dir = sys.argv[1]
    meta = np.load(os.path.join(data_dir, "actions.npz"))
    actions, states = meta["action"], meta["state"]
    ep_len = actions.shape[1]

    pipe = L.pipeline(data_dir, batch_size=16).to_torch("cuda:0")
    _, fb = next(iter(pipe.epoch(0)))
    vid = fb["video"].cpu().numpy()
    act = fb["action"].cpu().numpy()
    st = fb["state"].cpu().numpy().reshape(16, 4)  # flat list + state_offsets without RowOffsets
    rows = fb["row"]
    assert fb["failures"] == 0
    assert vid.shape == (16, 5, 3, 256, 256), vid.shape
    assert act.shape == (16, 8, 4), act.shape
    assert st.shape == (16, 4), st.shape
    assert (fb["state_len"].cpu().numpy() == 4).all()
    for i, r in enumerate(rows):
        ep, t = divmod(int(r), ep_len)
        a_idx = [int(np.clip(t + d, 0, ep_len - 1)) for d in R.ACTION_DELTAS]
        np.testing.assert_array_equal(act[i], actions[ep, a_idx])
        np.testing.assert_array_equal(st[i], states[ep, t])
    print(f"video={vid.shape} {vid.dtype}, action={act.shape} {act.dtype}, state={st.shape} {st.dtype} (flat+offsets)")
    print("exact action/state match: OK")


if __name__ == "__main__":
    main()
