"""Throughput, robotics policy input (LeRobot v3.0 pusht, diffusion-policy deltas, B 64): LeRobot's
__getitem__ path, ported (lerobot isn't installed here: its dependency tree pins its own torch) -
per sample the delta_timestamps query rows from the in-memory table (reference.item) and the video
frames by LeRobot's decode_video_frames_torchcodec, its default backend: a decoder per file kept
open in each worker, the frames by index (tolerance 1e-4 s) - in a torch DataLoader with its training script's
settings (persistent workers, prefetch 4, uint8 frames made float on the GPU; best num_workers), vs forebay on the dataset as-is (the
AV1 mp4 in place, one row per frame, CPU libdav1d decode, neighbour rows for the state / action chunks). Both deliver the two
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
import reference_optimized as O  # noqa: E402

root, index = sys.argv[1:3]
B = 64
VIDEO = os.path.join(root, "videos/observation.image/chunk-000/file-000.mp4")


_decoders: dict = {}  # (each worker process keeps its open decoders, as LeRobot's VideoDecoderCache does)


def decode_frames(path, timestamps, tolerance_s=1e-4):
    """LeRobot decode_video_frames_torchcodec, ported: a cached decoder per file, each timestamp's
    frame by its index at the average frame rate, as uint8 [T, 3, H, W]."""
    from torchcodec.decoders import VideoDecoder

    if path not in _decoders:
        _decoders[path] = VideoDecoder(path, seek_mode="approximate")
    decoder = _decoders[path]
    got = decoder.get_frames_at(indices=[round(t * decoder.metadata.average_fps) for t in timestamps])
    if (np.abs(np.asarray(got.pts_seconds) - np.asarray(timestamps)) > tolerance_s).any():
        raise RuntimeError(f"frames at {timestamps} not within {tolerance_s} s of the decoded {got.pts_seconds}")
    return got.data


class LeRobotItems(torch.utils.data.Dataset):
    def __init__(self, d):
        self.d = d

    def __len__(self):
        return len(self.d["episode"])

    def __getitem__(self, idx):
        it = R.item(self.d, idx)
        img = decode_frames(VIDEO, it["video_timestamps"].tolist())  # (uint8, as LeRobot's training asks for)
        return {"observation.image": img, "observation.state": torch.from_numpy(self.d["state"][it["observation.state"]]),
                "action": torch.from_numpy(self.d["action"][it["action"]]),
                "action_is_pad": torch.from_numpy(it["action_is_pad"])}


def original(workers, prefetch, d):
    dl = torch.utils.data.DataLoader(LeRobotItems(d), batch_size=B, shuffle=True, num_workers=workers,
                                     pin_memory=True, drop_last=True, persistent_workers=True, prefetch_factor=prefetch)

    def gen():
        while True:
            for b in dl:
                img = b["observation.image"].cuda(non_blocking=True)
                yield img.to(torch.float32) / 255.0, b["action"].cuda(non_blocking=True)  # (lerobot_train.py's step)
    return gen()


def forebay_run(pipe):
    def gen():
        it = pipe.to_torch("cuda:0").steps()
        try:
            for _, b in it:
                _bench._check(b)
                yield b["video"], b["action"]
        finally:
            it.close()
    return gen


if __name__ == "__main__":
    d = R.load(root)
    L.index(root, index)
    _bench.warm(root, index)
    up, up_set = _bench.best_loader(_bench.UPSTREAM, lambda w, p: original(w, p, d), warm=3, own=(4, 4))
    opt, opt_set = _bench.best_loader(_bench.OPTIMIZED, lambda w, p: O.loader(d, VIDEO, B, w, p), warm=3)
    fbp = L.pipeline(index, batch=B)
    tuned = _bench.tuned(fbp)
    _bench.compare("lerobot_pusht", {_bench.UPSTREAM: up, _bench.OPTIMIZED: opt, _bench.DEFAULT: forebay_run(fbp),
                                     _bench.TUNED: forebay_run(tuned)},
                   warm=4, settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: opt_set},
                   missing={_bench.PRIMED: "the videos already have the training size (96 x 96)"})
    _bench.profile("lerobot_pusht", "forebay default", fbp)
    _bench.profile("lerobot_pusht", "forebay tuned", tuned)
