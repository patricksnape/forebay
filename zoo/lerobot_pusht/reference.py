"""LeRobotDataset (v3.0) delta_timestamps semantics, ported (huggingface/lerobot
src/lerobot/datasets: feature_utils.get_delta_indices, utils.delta_window, dataset_reader
_get_query_indices / _get_query_timestamps; Apache-2.0): delta indices round(seconds x fps); query
rows anchor + delta clamped to the episode's rows [dataset_from_index, dataset_to_index) with
{key}_is_pad; video frames at the queried rows' timestamps + the episode's from_timestamp in the
(concatenated) video. Diffusion-policy pusht deltas.

Upstream (README.md links each line, and says where this differs):
https://github.com/huggingface/lerobot/tree/b07adcc5e3ce42c26a248236dbb3571f84c28c43
"""
import glob
import os

import numpy as np
import pyarrow.parquet as pq

FPS = 10
DELTAS = {"observation.image": [-0.1, 0.0], "observation.state": [-0.1, 0.0],
          "action": [-0.1 + 0.1 * k for k in range(16)]}


def load(root):
    t = pq.read_table(glob.glob(os.path.join(root, "data/chunk-000/*.parquet"))[0])
    e = pq.read_table(glob.glob(os.path.join(root, "meta/episodes/chunk-000/*.parquet"))[0])
    ep = t.column("episode_index").to_numpy()
    eps = {int(a): (int(b), int(c), float(d)) for a, b, c, d in zip(
        e.column("episode_index").to_numpy(), e.column("dataset_from_index").to_numpy(),
        e.column("dataset_to_index").to_numpy(), e.column("videos/observation.image/from_timestamp").to_numpy())}
    return dict(episode=ep, timestamp=t.column("timestamp").to_numpy().astype(np.float64),
                state=np.stack(t.column("observation.state").to_numpy(zero_copy_only=False)).astype(np.float32),
                action=np.stack(t.column("action").to_numpy(zero_copy_only=False)).astype(np.float32), episodes=eps)


def delta_indices(deltas, fps=FPS):
    return {k: [round(d * fps) for d in v] for k, v in deltas.items()}


def item(d, idx, deltas=DELTAS):
    """LeRobot __getitem__ for frame idx: per key the clamped rows and is_pad; the video key's
    decode timestamps."""
    e = int(d["episode"][idx])
    start, end, from_ts = d["episodes"][e]
    out = {}
    for k, di in delta_indices(deltas).items():
        q = idx + np.asarray(di)
        pad = (q < start) | (q >= end)
        rows = np.clip(q, start, end - 1)
        out[k] = rows
        out[f"{k}_is_pad"] = pad
    out["video_timestamps"] = from_ts + d["timestamp"][out["observation.image"]]
    return out
