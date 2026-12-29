"""Prepare synthetic SAM2-style H.264 video clips + per-frame moving-object masklets.
python zoo/video_sam2/prepare.py OUT_DIR [--n 32] [--frames 32] [--size 256]"""

import argparse
import os

import av
import numpy as np

import forebay


def write_h264(path: str, frames: np.ndarray, fps: int = 10) -> None:
    t, h, w, _ = frames.shape
    container = av.open(path, mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = w
    stream.height = h
    stream.pix_fmt = "yuv420p"
    stream.options = {"g": "8", "crf": "23", "preset": "ultrafast"}
    for i in range(t):
        vf = av.VideoFrame.from_ndarray(frames[i], format="rgb24")
        for pkt in stream.encode(vf):
            container.mux(pkt)
    for pkt in stream.encode():
        container.mux(pkt)
    container.close()


def generate(out_dir: str, n: int = 32, frames: int = 32, size: int = 256, seed: int = 0) -> None:
    vid_dir = os.path.join(out_dir, "videos")
    msk_dir = os.path.join(out_dir, "masks")
    os.makedirs(vid_dir, exist_ok=True)
    os.makedirs(msk_dir, exist_ok=True)

    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    vid_paths, msk_paths = [], []
    media_bytes, idx_bytes, msk_bytes = [], [], []
    for i in range(n):
        rgb = np.empty((frames, size, size, 3), dtype=np.uint8)
        msk = np.zeros((frames, size, size), dtype=np.uint8)
        cx0, cy0 = float(rng.uniform(48, size - 48)), float(rng.uniform(48, size - 48))
        vx, vy = float(rng.uniform(-3.0, 3.0)), float(rng.uniform(-3.0, 3.0))
        rad = float(rng.uniform(22, 36))
        color = rng.integers(80, 255, size=3, dtype=np.uint8)
        for t in range(frames):
            cx = float(np.clip(cx0 + vx * t, rad + 4, size - rad - 4))
            cy = float(np.clip(cy0 + vy * t, rad + 4, size - rad - 4))
            bg = np.full((size, size, 3), 24 + (i * 5) % 40, dtype=np.uint8)
            obj = ((xx - cx) ** 2 + (yy - cy) ** 2) <= rad ** 2
            bg[obj] = color
            rgb[t] = bg
            msk[t, obj] = 1
        vp = os.path.join(vid_dir, f"clip_{i:04d}.mp4")
        mp = os.path.join(msk_dir, f"clip_{i:04d}.npy")
        write_h264(vp, rgb)
        np.save(mp, msk)
        vid_paths.append(vp)
        msk_paths.append(mp)
        with open(vp, "rb") as f:
            media_bytes.append(f.read())
        idx_bytes.append(forebay._forebay.ingest(vp)[0])
        msk_bytes.append(msk.tobytes())

    idx_dir = os.path.join(out_dir, "index")
    forebay.writer.write(
        idx_dir,
        {
            "media": forebay.writer.Blob(),
            "media_index": forebay.writer.Blob(),
            "mask": forebay.writer.Blob(),
            "width": np.int64,
            "height": np.int64,
        },
        [
            {
                "media": media_bytes,
                "media_index": idx_bytes,
                "mask": msk_bytes,
                "width": [size] * n,
                "height": [size] * n,
            }
        ],
        kinds={
            "media": forebay.kinds.Kind(forebay.Codec.H264),
            "mask": forebay.kinds.Kind(forebay.Codec.RAW, forebay.DType.UINT8, (None, size, size)),
        },
        overwrite=True,
    )
    print(f"Prepared {n} H.264 clips + masklets ({frames}x{size}x{size}) in {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out_dir")
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--frames", type=int, default=32)
    p.add_argument("--size", type=int, default=256)
    args = p.parse_args()
    generate(args.out_dir, n=args.n, frames=args.frames, size=args.size)
