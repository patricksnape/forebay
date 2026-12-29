"""Prepare synthetic NWM/Cosmos-style world-model episodes: H.264 video + ego-motion actions parquet (1 row per frame).
python zoo/wm_action_video/prepare.py OUT_DIR [--episodes 16] [--ep-len 64] [--size 256]"""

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


def generate(out_dir: str, episodes: int = 16, ep_len: int = 64, size: int = 256, fps: int = 10, seed: int = 0) -> None:
    vid_dir = os.path.join(out_dir, "videos")
    os.makedirs(vid_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    media_col, ep_col, fi_col, ts_col, act_col, state_col = [], [], [], [], [], []
    yy, xx = np.mgrid[0:size, 0:size]
    for ep in range(episodes):
        rgb = np.empty((ep_len, size, size, 3), dtype=np.uint8)
        pos = np.zeros((ep_len, 4), dtype=np.float32)  # (x, y, z, yaw)
        acts = rng.normal(0.0, 0.25, size=(ep_len, 4)).astype(np.float32)
        for t in range(ep_len):
            if t > 0:
                pos[t] = pos[t - 1] + acts[t - 1]
            # Smooth procedural egocentric scene shifted by (x, y)
            sx = pos[t, 0] * 12.0
            sy = pos[t, 1] * 12.0
            r = ((xx + sx) * 2.0 + (ep * 29)) % 256
            g = ((yy + sy) * 2.0 + (ep * 17)) % 256
            b = ((xx + yy + sx + sy) % 256)
            rgb[t] = np.stack([r, g, b], axis=-1).astype(np.uint8)

        vp = os.path.join(vid_dir, f"ep_{ep:04d}.mp4")
        write_h264(vp, rgb, fps=fps)
        for t in range(ep_len):
            media_col.append(vp)
            ep_col.append(ep)
            fi_col.append(t)
            ts_col.append(float(t) / fps)
            state_col.append(pos[t])
            act_col.append(acts[t])

    np.savez(
        os.path.join(out_dir, "actions.npz"),
        state=np.asarray(state_col, dtype=np.float32).reshape(episodes, ep_len, 4),
        action=np.asarray(act_col, dtype=np.float32).reshape(episodes, ep_len, 4),
    )

    forebay.index.table(
        os.path.join(out_dir, "index"),
        {
            "media": media_col,
            "episode": ep_col,
            "frame_index": fi_col,
            "video_time": ts_col,
            "state": state_col,
            "action": act_col,
        },
        file_columns={"media": forebay.index.File()},
        overwrite=True,
    )
    print(f"Prepared {episodes} world-model episodes ({ep_len} frames each, {size}x{size}) in {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out_dir")
    p.add_argument("--episodes", type=int, default=16)
    p.add_argument("--ep-len", type=int, default=64)
    p.add_argument("--size", type=int, default=256)
    args = p.parse_args()
    generate(args.out_dir, episodes=args.episodes, ep_len=args.ep_len, size=args.size)
