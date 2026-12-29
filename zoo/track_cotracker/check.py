"""Equivalence check for track_cotracker: visible tracked points land on bright marker squares after HFlip."""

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
    tr = fb["tracks"].cpu().numpy()
    vs = fb["vis"].cpu().numpy()
    assert fb["failures"] == 0
    hits, total = 0, 0
    for i in range(vid.shape[0]):
        for t in range(vid.shape[1]):
            for k in range(tr.shape[2]):
                if not vs[i, t, k]:
                    continue
                ix = int(round(float(tr[i, t, k, 0])))
                iy = int(round(float(tr[i, t, k, 1])))
                if 0 <= ix < 256 and 0 <= iy < 256:
                    total += 1
                    if vid[i, t, :, iy, ix].max() > 100:
                        hits += 1
    rate = hits / max(total, 1)
    assert rate > 0.99, f"track alignment too low: {hits}/{total} ({rate:.3f})"
    print(f"video={vid.shape} tracks={tr.shape} vis={vs.shape} track_hits={hits}/{total} ({rate:.4%})")
    print("OK")


if __name__ == "__main__":
    main()
