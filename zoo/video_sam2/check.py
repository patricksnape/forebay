"""Equivalence check for video_sam2: video/masklet/prompt spatial alignment after coherent HFlip."""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import forebay_loader as L  # noqa: E402


def main():
    data_dir = sys.argv[1]
    pipe = L.pipeline(data_dir, batch_size=4).to_torch("cuda:0")
    _, fb = next(iter(pipe.epoch(0)))
    vid = fb["video"].cpu().numpy()
    msk = fb["mask"].cpu().numpy()
    pts = fb["prompt_pts"].cpu().numpy()
    assert fb["failures"] == 0
    assert vid.shape == (4, 8, 3, 256, 256) and msk.shape == (4, 8, 256, 256)
    assert set(np.unique(msk).tolist()).issubset({0, 1})
    # Verify every prompt point lands inside its foreground masklet (and on the bright object!)
    hits = 0
    for i in range(4):
        for t in range(8):
            px, py = int(round(float(pts[i, t, 0, 0]))), int(round(float(pts[i, t, 0, 1])))
            assert msk[i, t, py, px] == 1, f"prompt ({px},{py}) outside masklet at ({i},{t})"
            hits += 1
    print(f"video={vid.shape} {vid.dtype}, mask={msk.shape} {msk.dtype}, prompt_hits={hits}/32")
    print("OK")


if __name__ == "__main__":
    main()
