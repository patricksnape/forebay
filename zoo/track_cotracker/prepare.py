"""Prepare synthetic CoTracker3-style H.264 clips + dense 2D point tracks [T, N, 2] + visibility [T, N].
python zoo/track_cotracker/prepare.py OUT_DIR [--n 32] [--frames 24] [--n-pts 64] [--size 256]"""

import argparse
import os

import av
import numpy as np

import forebay


def write_h264(path: str, frames: np.ndarray, fps: int = 12) -> None:
    t, h, w, _ = frames.shape
    container = av.open(path, mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = w
    stream.height = h
    stream.pix_fmt = "yuv420p"
    stream.options = {"g": "8", "crf": "22", "preset": "ultrafast"}
    for i in range(t):
        vf = av.VideoFrame.from_ndarray(frames[i], format="rgb24")
        for pkt in stream.encode(vf):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()


def generate(out_dir: str, n: int = 32, frames: int = 24, n_pts: int = 64, size: int = 256, seed: int = 0) -> None:
    vid_dir = os.path.join(out_dir, "videos")
    trk_dir = os.path.join(out_dir, "tracks")
    os.makedirs(vid_dir, exist_ok=True)
    os.makedirs(trk_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    vid_paths, trk_paths = [], []
    media_bytes, idx_bytes, trk_bytes, vis_bytes = [], [], [], []
    for i in range(n):
        p0 = rng.uniform(24, size - 24, size=(n_pts, 2)).astype(np.float32)
        vel = rng.uniform(-2.5, 2.5, size=(n_pts, 2)).astype(np.float32)
        colors = rng.integers(140, 255, size=(n_pts, 3), dtype=np.uint8)
        rgb = np.full((frames, size, size, 3), 20 + (i * 7) % 30, dtype=np.uint8)
        tracks = np.empty((frames, n_pts, 2), dtype=np.float32)
        vis = np.ones((frames, n_pts), dtype=bool)
        for t in range(frames):
            xy = p0 + vel * t
            tracks[t] = xy
            in_b = (xy[:, 0] >= 2) & (xy[:, 0] < size - 2) & (xy[:, 1] >= 2) & (xy[:, 1] < size - 2)
            vis[t] = in_b
            for k in range(n_pts):
                if in_b[k]:
                    ix, iy = int(round(float(xy[k, 0]))), int(round(float(xy[k, 1])))
                    rgb[t, iy - 2 : iy + 3, ix - 2 : ix + 3] = colors[k]
        vp = os.path.join(vid_dir, f"clip_{i:04d}.mp4")
        tp = os.path.join(trk_dir, f"clip_{i:04d}.npz")
        write_h264(vp, rgb)
        np.savez(tp, tracks=tracks, vis=vis)
        vid_paths.append(vp)
        trk_paths.append(tp)
        with open(vp, "rb") as f:
            media_bytes.append(f.read())
        idx_bytes.append(forebay._forebay.ingest(vp)[0])
        trk_bytes.append(tracks.tobytes())
        vis_bytes.append(vis.tobytes())

    forebay.writer.write(
        os.path.join(out_dir, "index"),
        {
            "media": forebay.writer.Blob(),
            "media_index": forebay.writer.Blob(),
            "tracks": forebay.writer.Blob(),
            "vis": forebay.writer.Blob(),
            "width": np.int64,
            "height": np.int64,
        },
        [
            {
                "media": media_bytes,
                "media_index": idx_bytes,
                "tracks": trk_bytes,
                "vis": vis_bytes,
                "width": [size] * n,
                "height": [size] * n,
            }
        ],
        kinds={
            "media": forebay.kinds.Kind(forebay.Codec.H264),
            "tracks": forebay.kinds.Kind(forebay.Codec.RAW, forebay.DType.FLOAT32, (None, n_pts, 2)),
            "vis": forebay.kinds.Kind(forebay.Codec.RAW, forebay.DType.BOOL, (None, n_pts)),
        },
        overwrite=True,
    )
    print(f"Prepared {n} H.264 clips + {n_pts} dense point tracks ({frames}x{size}x{size}) in {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out_dir")
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--n-pts", type=int, default=64)
    p.add_argument("--size", type=int, default=256)
    args = p.parse_args()
    generate(args.out_dir, n=args.n, frames=args.frames, n_pts=args.n_pts, size=args.size)
