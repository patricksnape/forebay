"""forebay: 300VW face clips (video units with face boxes, crop=forebay.VideoCrop.UNITS with box jitter), each
frame's 68 landmarks (pixel-index coordinates, as 300VW stores them) gathered into output pixels
by a .map stage, then .augment with STAR's
geometry: HFlip(0.5, pairs = 300W's mirror map) and RandomAffine(dist=forebay.Dist.NORMAL: rotation sigma 18
degrees, scale sigma 0.1, shift sigma 0.05), landmarks as a points target (one draw per clip)."""
import json
import os

import numpy as np
import torch

import forebay
from reference import FLIP_300W

GEO = (forebay.HFlip(0.5, pairs=FLIP_300W), forebay.RandomAffine(degrees=18, scale=0.1, translate=(0.05, 0.05), dist=forebay.Dist.NORMAL))


class Landmarks:
    """Map stage: batch["lmk"] float32 [B, T, 68, 2] in output pixels (from batch["frame"] / ["crop"])."""

    def __init__(self, meta, size):
        self.lm = dict(np.load(os.path.join(meta, "landmarks.npz")))
        self.vids = [os.path.basename(os.path.dirname(p)) for p in open(os.path.join(meta, "videos.txt")).read().split()]
        self.size = size

    def __call__(self, b):
        fr, cr = b["frame"].cpu().numpy(), b["crop"].cpu().numpy()
        pts = np.stack([self.lm[self.vids[r]][np.clip(fr[i], 0, len(self.lm[self.vids[r]]) - 1)]
                        for i, r in enumerate(b["row"])])
        pts = forebay.geometric.crop_points(pts, cr[:, None], self.size, coords=forebay.Coords.INDEX)  # (300VW: pixel-index points)
        out = dict(b)
        out["lmk"] = torch.as_tensor(pts.astype(np.float32), device=b["video"].device)
        return out


def pipeline(uri, meta, batch=8, frames=8, size=256, jitter=(0.1, 0.05), seed=0, augment=True, decode=forebay.VideoDecode.NVDEC):
    units = json.load(open(os.path.join(meta, "units.json")))
    table = forebay.UnitTable(video=tuple(u[0] for u in units), start=tuple(u[1] for u in units),
                         end=tuple(u[2] for u in units), box=tuple(tuple(u[3]) for u in units))
    p = (forebay.Pipeline(forebay.Plan(forebay.Dataset(uri), batch=batch, seed=seed, units=table))
         .video(frames=frames, stride=1, size=size, crop=forebay.VideoCrop.UNITS, crop_jitter=tuple(jitter), decode=decode)
         .map(Landmarks(meta, size)))
    if augment:
        p = p.augment(*GEO, columns=("video",), targets={"lmk": forebay.Role.POINTS_INDEX})
    return p


class PrecropLandmarks:
    """Map stage for pipeline_precrop: each unit's landmarks into its pre-cut video's pixels
    (precrop.json: the source square [X0, Y0, S] scaled to side), then into output pixels."""

    def __init__(self, meta, size):
        pc = json.load(open(os.path.join(meta, "precrop.json")))
        self.side, self.units = pc["side"], pc["units"]
        self.lm = dict(np.load(os.path.join(meta, "landmarks.npz")))
        self.vids = [os.path.basename(os.path.dirname(p)) for p in open(os.path.join(meta, "videos.txt")).read().split()]
        self.size = size

    def __call__(self, b):
        fr, cr = b["frame"].cpu().numpy(), b["crop"].cpu().numpy()
        pts = []
        for i, r in enumerate(b["row"]):
            v, f0, n, (x0, y0, s) = self.units[int(r)]
            # source pixels -> the pre-cut video's (its square [x0, y0, s] scaled to side)
            src = self.lm[self.vids[v]][f0 + np.clip(fr[i], 0, n - 1)][None]
            pts.append(forebay.geometric.crop_points(src, np.array([[x0, y0, s]]), self.side, coords=forebay.Coords.INDEX)[0])
        pts = forebay.geometric.crop_points(np.stack(pts), cr[:, None], self.size, coords=forebay.Coords.INDEX)
        out = dict(b)
        out["lmk"] = torch.as_tensor(pts.astype(np.float32), device=b["video"].device)
        return out


def pipeline_precrop(uri, meta, batch=8, frames=8, size=256, jitter=(0.1, 0.05), seed=0, augment=True,
                     decode=forebay.VideoDecode.HYBRID):
    """Baked: each unit pre-cut as its own small video around its face (bench/loadbench precrop_300vw:
    the box x 1.2 at 308^2, H.264, keyframe every 0.5 s), so decoding reads ~13% of the source
    frames' pixels; the box is the centred square, jittered and cropped as in `pipeline`."""
    side = json.load(open(os.path.join(meta, "precrop.json")))["side"]
    b0 = side / 1.2
    box = ((side - b0) / 2, (side - b0) / 2, (side + b0) / 2, (side + b0) / 2)
    n = len(json.load(open(os.path.join(meta, "precrop.json")))["units"])
    p = (forebay.Pipeline(forebay.Plan(forebay.Dataset(uri), batch=batch, seed=seed))
         .video(frames=frames, stride=1, size=size, crop=[box] * n, crop_jitter=tuple(jitter), decode=decode)
         .map(PrecropLandmarks(meta, size)))
    if augment:
        p = p.augment(*GEO, columns=("video",), targets={"lmk": forebay.Role.POINTS_INDEX})
    return p


class FrameLandmarks:
    """Map stage for pipeline_frames: rows are global frame indices (frame-order ingest)."""

    def __init__(self, meta, size):
        self.lm = dict(np.load(os.path.join(meta, "landmarks.npz")))
        self.vids = [os.path.basename(os.path.dirname(p)) for p in open(os.path.join(meta, "videos.txt")).read().split()]
        counts = [len(os.listdir(os.path.join(meta, "frames", v))) for v in self.vids]
        self.first = np.concatenate([[0], np.cumsum(counts)[:-1]])
        self.row_video = np.repeat(np.arange(len(self.vids)), counts)
        self.size = size

    def __call__(self, b):
        rows, cr = np.asarray(b["row"].cpu() if hasattr(b["row"], "cpu") else b["row"]), np.asarray(b["crop"])
        v = self.row_video[rows]
        f = rows - self.first[v]
        pts = np.stack([[self.lm[self.vids[v[i, j]]][f[i, j]] for j in range(rows.shape[1])] for i in range(rows.shape[0])])
        pts = forebay.geometric.crop_points(pts, cr, self.size, coords=forebay.Coords.INDEX)
        out = dict(b)
        out["lmk"] = torch.as_tensor(pts.astype(np.float32), device=b["image"].device)
        return out


def frame_units(meta):
    """The tracking units as clip units over the frame-order JPEG ingest: (first row, frames, box)."""
    units = json.load(open(os.path.join(meta, "units.json")))
    vids = [os.path.basename(os.path.dirname(p)) for p in open(os.path.join(meta, "videos.txt")).read().split()]
    counts = [len(os.listdir(os.path.join(meta, "frames", v))) for v in vids]
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    f0 = [int(first[v] + round(t0 * 25)) for v, t0, _, _ in units]
    n = [int(round(t1 * 25)) - int(round(t0 * 25)) for _, t0, t1, _ in units]
    return forebay.ClipUnits(first=f0, rows=n, box=[box for *_, box in units])


def pipeline_frames(uri, meta, batch=8, frames=8, size=256, jitter=(0.1, 0.05), seed=0, augment=True):
    """The canonical's own data: the pre-extracted JPEG frames (ingested in frame order) through the
    image lane's clip mode: only each face box is decoded (libjpeg-turbo region + DCT scaling)."""
    p = (forebay.Pipeline(forebay.Plan(forebay.Dataset(uri), batch=batch, seed=seed))
         .image(size=size, clips=forebay.Clips(frames, frame_units(meta), jitter=jitter))
         .map(FrameLandmarks(meta, size)))
    if augment:
        p = p.augment(*GEO, columns=("image",), targets={"lmk": forebay.Role.POINTS_INDEX})
    return p
