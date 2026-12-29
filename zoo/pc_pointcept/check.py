"""Equivalence check for pc_pointcept: exact ragged points, intensity, offsets match reference."""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import forebay_loader as L  # noqa: E402
import reference as R  # noqa: E402


def main():
    data_dir = sys.argv[1]
    raw_dir = os.path.join(data_dir, "raw")
    idx_dir = os.path.join(data_dir, "index")

    import forebay

    ds = forebay.Dataset(idx_dir)
    plan = forebay.Plan(ds, global_batch_size=8, shuffle=forebay.Shuffle.NONE, last=forebay.Last.PARTIAL)
    pipe = forebay.Pipeline(
        plan,
        forebay.Tensor("cloud", decoder=forebay.Decoder("pointcloud", options={"intensity": True})),
    ).to_torch("cuda:0")
    _, fb = next(iter(pipe.epoch(0)))
    r_pts, r_int, r_off = R.collate_pointcept([R.read_ply(os.path.join(raw_dir, f"cloud_{i:04d}.ply")) for i in range(8)])

    print("forebay batch keys:", sorted(fb.keys()))
    f_pts = fb["cloud"].cpu().numpy()
    f_int = fb["cloud_intensity"].cpu().numpy()
    f_off = fb["cloud_offsets"].cpu().numpy()
    assert np.allclose(f_pts, r_pts.numpy(), atol=0, rtol=0), "points mismatch"
    assert np.allclose(f_int, r_int.numpy(), atol=0, rtol=0), "intensity mismatch"
    assert np.array_equal(f_off, r_off.numpy()), f"offsets mismatch: {f_off} vs {r_off.numpy()}"
    assert fb["failures"] == 0
    print(f"EXACT match: cloud={f_pts.shape} {f_pts.dtype}, intensity={f_int.shape} {f_int.dtype}, offsets={f_off.shape}")
    print("OK")


if __name__ == "__main__":
    main()
