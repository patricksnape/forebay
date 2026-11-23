"""W7 face tracking clips (300VW): (uint8 [B, T, 3, S, S] on the GPU, float32 landmarks [B, T, 68, 2]
in output pixels). Units are 2 s windows with a face box (convert_300vw); each clip is T consecutive
frames at a random start inside its unit, cropped around the unit's box with size / shift jitter.

frames: the frame-folder pipeline most landmark codebases use (STAR AlignmentDataset style:
    cv2.imread per frame, one affine crop + resize per clip with cv2.warpAffine, landmarks mapped by
    the same matrix) in DataLoader workers.
forebay: the videos ingested to Lance (H.264, 0.5 s GOPs), Plan(units=UnitTable(..., box=...)),
    .video(crop="units"): decode + crop + resize on the GPU; landmarks gathered by batch["frame"] and
    mapped by batch["crop"].
"""
import json
import os

import numpy as np


def _units(meta):
    return json.load(open(os.path.join(meta, "units.json")))


def _jitter_box(box, rng, js, jt):
    x0, y0, x1, y1 = box
    size = max(x1 - x0, y1 - y0) * (1 + js * rng.uniform(-1, 1))
    cx = (x0 + x1) / 2 + jt * size * rng.uniform(-1, 1)
    cy = (y0 + y1) / 2 + jt * size * rng.uniform(-1, 1)
    return cx - size / 2, cy - size / 2, size


class _Clips:
    def __init__(self, meta, frames, size, jitter):
        self.meta, self.units, self.T, self.S, self.jitter = meta, _units(meta), frames, size, jitter
        self.vids = [os.path.basename(os.path.dirname(p)) for p in open(os.path.join(meta, "videos.txt")).read().split()]
        self.lm = None

    def __len__(self):
        return len(self.units)

    def __getitem__(self, i):
        import cv2
        import torch

        if self.lm is None:
            self.lm = dict(np.load(os.path.join(self.meta, "landmarks.npz")))
        cv2.setNumThreads(1)
        rng = np.random.default_rng()
        v, t0, t1, box = self.units[i]
        name = self.vids[v]
        f0, f1 = int(round(t0 * 25)), int(round(t1 * 25))
        s = int(rng.integers(f0, max(f0 + 1, f1 - self.T + 1)))
        x, y, w = _jitter_box(box, rng, *self.jitter)
        k = self.S / w
        M = np.array([[k, 0, -x * k], [0, k, -y * k]], np.float32)
        out = np.empty((self.T, self.S, self.S, 3), np.uint8)
        for j in range(self.T):
            im = cv2.imread(os.path.join(self.meta, "frames", name, f"{s + j:06d}.jpg"), cv2.IMREAD_COLOR)
            out[j] = cv2.warpAffine(im, M, (self.S, self.S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out = out[..., ::-1]  # BGR -> RGB
        lmk = (self.lm[name][s:s + self.T] - [x, y]) * k
        return torch.from_numpy(np.ascontiguousarray(out)).permute(0, 3, 1, 2), torch.from_numpy(lmk.astype(np.float32))


def frames(meta: str, batch: int = 8, frames: int = 8, size: int = 256, workers: int = 10, jitter=(0.1, 0.05)):
    import torch

    dl = torch.utils.data.DataLoader(_Clips(meta, frames, size, tuple(jitter)), batch_size=batch, shuffle=True,
                                     num_workers=workers, pin_memory=True, drop_last=True, persistent_workers=True)
    while True:
        for x, l in dl:
            yield x, l


def forebay(uri: str, meta: str, batch: int = 8, frames: int = 8, size: int = 256, jitter=(0.1, 0.05),
            decode: str = "nvdec", cpu_threads: int | None = None):
    import torch
    import forebay as fb

    units = _units(meta)
    vids = [os.path.basename(os.path.dirname(p)) for p in open(os.path.join(meta, "videos.txt")).read().split()]
    lm = dict(np.load(os.path.join(meta, "landmarks.npz")))
    table = fb.UnitTable(video=tuple(u[0] for u in units), start=tuple(u[1] for u in units),
                         end=tuple(u[2] for u in units), box=tuple(tuple(u[3]) for u in units))
    pipe = (fb.Pipeline(fb.Plan(fb.Dataset(uri), batch=batch, units=table))
            .video(frames=frames, stride=1, size=size, crop="units", crop_jitter=tuple(jitter), decode=decode,
                   cpu_threads=cpu_threads).to_torch("cuda:0"))
    for _, b in pipe:
        fr, cr = b["frame"].numpy(), b["crop"].numpy()
        pts = np.stack([lm[vids[r]][np.clip(fr[i], 0, len(lm[vids[r]]) - 1)] for i, r in enumerate(b["row"])])
        pts = (pts - cr[:, None, None, :2]) * (size / cr[:, None, None, 2:3])
        yield b["video"], torch.from_numpy(pts.astype(np.float32))
