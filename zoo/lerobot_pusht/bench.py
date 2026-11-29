"""Throughput, robotics policy input (LeRobot v3.0 pusht, diffusion-policy deltas, B 64): LeRobot's
__getitem__ path, ported (lerobot isn't installed here: its dependency tree pins its own torch) -
per sample the delta_timestamps query rows from the in-memory table (reference.item) and the video
frames by LeRobot's decode_video_frames_torchvision with the pyav backend: open the episode mp4,
seek to the first query timestamp, decode forward to the last, keep the closest frame of each
(tolerance 1e-4 s) - in a torch DataLoader (best num_workers), vs forebay on the dataset as-is (the
AV1 mp4 in place, CPU libdav1d decode, offsets for the state / action chunks). Both deliver the two
96^2 frames, 2 states and a 16-step action chunk per sample on the GPU.
python zoo/lerobot_pusht/bench.py PUSHT_ROOT INDEX_DIR"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import _bench  # noqa: E402
import forebay_loader as L  # noqa: E402
import reference as R  # noqa: E402

root, index = sys.argv[1:3]
B = 64
VIDEO = os.path.join(root, "videos/observation.image/chunk-000/file-000.mp4")


def decode_frames(path, timestamps, tolerance_s=1e-4):
    """LeRobot decode_video_frames_torchvision (pyav backend), ported: seek to the first
    timestamp (the keyframe before it), decode forward until past the last, return the closest
    decoded frame of each timestamp as uint8 [T, 3, H, W]."""
    import av

    first, last = min(timestamps), max(timestamps)
    frames, pts = [], []
    with av.open(path) as c:
        st = c.streams.video[0]
        c.seek(int(first / st.time_base), stream=st, backward=True, any_frame=False)
        for f in c.decode(st):
            t = float(f.pts * st.time_base)
            frames.append(f.to_ndarray(format="rgb24"))
            pts.append(t)
            if t >= last:
                break
    q, p = np.asarray(timestamps)[:, None], np.asarray(pts)[None, :]
    dist = np.abs(q - p)
    j = dist.argmin(1)
    if (dist[np.arange(len(j)), j] > tolerance_s).any():
        raise RuntimeError(f"frames at {timestamps} not within {tolerance_s} s of the decoded {pts}")
    return torch.from_numpy(np.stack([frames[k] for k in j])).permute(0, 3, 1, 2)


class LeRobotItems(torch.utils.data.Dataset):
    def __init__(self, d):
        self.d = d

    def __len__(self):
        return len(self.d["episode"])

    def __getitem__(self, idx):
        it = R.item(self.d, idx)
        img = decode_frames(VIDEO, it["video_timestamps"].tolist()).float() / 255.0  # (LeRobot: float [0, 1])
        return {"observation.image": img, "observation.state": torch.from_numpy(self.d["state"][it["observation.state"]]),
                "action": torch.from_numpy(self.d["action"][it["action"]]),
                "action_is_pad": torch.from_numpy(it["action_is_pad"])}


def canonical(workers, d):
    dl = torch.utils.data.DataLoader(LeRobotItems(d), batch_size=B, shuffle=True, num_workers=workers,
                                     pin_memory=True, drop_last=True)

    def gen():
        while True:
            for b in dl:
                yield b["observation.image"].cuda(non_blocking=True), b["action"].cuda(non_blocking=True)
    return gen()


def forebay_run(pipe):
    def gen():
        it = iter(pipe.to_torch("cuda:0"))
        try:
            for _, b in it:
                _bench._check(b)
                yield b["video"], b["action"]
        finally:
            it.close()
    return gen


if __name__ == "__main__":
    d = R.load(root)
    _bench.warm(root, index)
    w, _ = _bench.best_workers(lambda w: canonical(w, d), options=(4, 8, 12), batches=10, warm=3)
    fbp = L.pipeline(index, d, batch=B)
    import forebay

    rep = forebay.tune(fbp)
    print(f"  tuned: {rep.tuning}")
    tuned = fbp.tuned(rep.tuning)
    _bench.compare("lerobot_pusht", {f"LeRobot __getitem__ path, ported (workers {w})": lambda: canonical(w, d),
                                     "forebay (AV1 in place, CPU decode, offsets)": forebay_run(fbp),
                                     "forebay tuned": forebay_run(tuned)}, batches=30, warm=4)
    _bench.profile("lerobot_pusht", "forebay", fbp)
    _bench.profile("lerobot_pusht", "forebay tuned", tuned)
