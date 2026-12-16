"""300VW face clips with STAR's augmentation, loaded with forebay.

Each unit is a face track with its box, and the video lane crops each clip to
the box with jitter. A map stage gathers each frame's 68 landmarks into output
pixels, and `.transform` applies STAR's geometric augmentation with one draw per
clip, moving the landmarks with it. The batch holds:

- `batch["video"]` (`batch["image"]` from `pipeline_frames`): the face clips;
- `batch["lmk"]`: float32 [B, T, 68, 2], the landmarks in output pixels.

`pipeline` reads the videos as they are. `pipeline_precrop` and
`pipeline_frames` are two faster variants over other copies of the data.
"""

import json
import os

import numpy as np
import torch

import forebay

from reference import FLIP_300W

# STAR's geometric augmentation: a flip that swaps 300W's left and right
# landmarks, and an affine warp with normally distributed rotation, scale and
# shift.
GEO = (
    forebay.HFlip(0.5, pairs=FLIP_300W),
    forebay.RandomAffine(
        degrees=18, scale=0.1, translate=(0.05, 0.05), dist=forebay.Dist.NORMAL
    ),
)


class Landmarks:
    """Map stage that moves each frame's landmarks into output pixels.

    It adds `batch["lmk"]` (float32 [B, T, 68, 2]), found from `batch["frame"]`
    and `batch["crop"]`.
    """

    def __init__(self, meta: str, size: int) -> None:
        self.lm = dict(np.load(os.path.join(meta, "landmarks.npz")))
        self.vids = [
            os.path.basename(os.path.dirname(p))
            for p in open(os.path.join(meta, "videos.txt")).read().split()
        ]
        self.size = size

    def __call__(self, b: forebay.Batch) -> forebay.Batch:
        fr, cr = b["frame"].cpu().numpy(), b["crop"].cpu().numpy()
        pts = np.stack(
            [
                self.lm[self.vids[r]][
                    np.clip(fr[i], 0, len(self.lm[self.vids[r]]) - 1)
                ]
                for i, r in enumerate(b["row"])
            ]
        )
        # 300VW stores pixel-index points.
        pts = forebay.geometric.crop_points(
            pts, cr[:, None], self.size, coords=forebay.Coords.INDEX
        )
        out = dict(b)
        out["lmk"] = torch.as_tensor(
            pts.astype(np.float32), device=b["video"].device
        )
        return out


def pipeline(
    uri: str,
    meta: str,
    batch: int = 8,
    frames: int = 8,
    size: int = 256,
    jitter: tuple[float, float] = (0.1, 0.05),
    seed: int = 0,
    augment: bool = True,
    decode: forebay.VideoDecode = forebay.VideoDecode.NVDEC,
) -> forebay.Pipeline:
    """Read the 300VW videos as they are, one unit per face track."""
    units = json.load(open(os.path.join(meta, "units.json")))
    table = forebay.UnitTable(
        video=tuple(u[0] for u in units),
        start=tuple(u[1] for u in units),
        end=tuple(u[2] for u in units),
        box=tuple(tuple(u[3]) for u in units),
    )
    p = (
        forebay.Pipeline(
            forebay.Plan(
                forebay.Dataset(uri),
                global_batch_size=batch,
                seed=seed,
                units=table,
            )
        )
        .video(
            frames=frames,
            stride=1,
            crop=forebay.VideoCrop.UNITS,
            crop_jitter=tuple(jitter),
            decode=decode,
        )
        .transform(forebay.Resize((size, size)))
        .map(Landmarks(meta, size))
    )
    if augment:
        p = p.transform(
            *GEO, columns=("video",), targets={"lmk": forebay.Role.POINTS_INDEX}
        )
    return p


class PrecropLandmarks:
    """Map stage for `pipeline_precrop` that adds `batch["lmk"]`.

    Each unit's landmarks go first into its pre-cut video's pixels and then into
    output pixels. precrop.json gives each unit's source square [X0, Y0, S],
    which was scaled to `side`.
    """

    def __init__(self, meta: str, size: int) -> None:
        pc = json.load(open(os.path.join(meta, "precrop.json")))
        self.side, self.units = pc["side"], pc["units"]
        self.lm = dict(np.load(os.path.join(meta, "landmarks.npz")))
        self.vids = [
            os.path.basename(os.path.dirname(p))
            for p in open(os.path.join(meta, "videos.txt")).read().split()
        ]
        self.size = size

    def __call__(self, b: forebay.Batch) -> forebay.Batch:
        fr, cr = b["frame"].cpu().numpy(), b["crop"].cpu().numpy()
        pts = []
        for i, r in enumerate(b["row"]):
            v, f0, n, (x0, y0, s) = self.units[int(r)]
            # Source pixels to the pre-cut video's pixels: its square [x0, y0,
            # s] scaled to side.
            src = self.lm[self.vids[v]][f0 + np.clip(fr[i], 0, n - 1)][None]
            pts.append(
                forebay.geometric.crop_points(
                    src,
                    np.array([[x0, y0, s]]),
                    self.side,
                    coords=forebay.Coords.INDEX,
                )[0]
            )
        pts = forebay.geometric.crop_points(
            np.stack(pts), cr[:, None], self.size, coords=forebay.Coords.INDEX
        )
        out = dict(b)
        out["lmk"] = torch.as_tensor(
            pts.astype(np.float32), device=b["video"].device
        )
        return out


def pipeline_precrop(
    uri: str,
    meta: str,
    batch: int = 8,
    frames: int = 8,
    size: int = 256,
    jitter: tuple[float, float] = (0.1, 0.05),
    seed: int = 0,
    augment: bool = True,
    decode: forebay.VideoDecode = forebay.VideoDecode.HYBRID,
) -> forebay.Pipeline:
    """Read a primed dataset in which each unit is pre-cut as its own small
    video around its face.

    bench/loadbench's precrop_300vw makes the primed dataset: the box x 1.2 at
    308^2, H.264, with a keyframe every 0.5 s. Decoding then reads about 13% of
    the source frames' pixels. The face box is the centred square, jittered and
    cropped as in `pipeline`.
    """
    side = json.load(open(os.path.join(meta, "precrop.json")))["side"]
    b0 = side / 1.2
    box = ((side - b0) / 2, (side - b0) / 2, (side + b0) / 2, (side + b0) / 2)
    n = len(json.load(open(os.path.join(meta, "precrop.json")))["units"])
    p = (
        forebay.Pipeline(
            forebay.Plan(
                forebay.Dataset(uri), global_batch_size=batch, seed=seed
            )
        )
        .video(
            frames=frames,
            stride=1,
            crop=[box] * n,
            crop_jitter=tuple(jitter),
            decode=decode,
        )
        .transform(forebay.Resize((size, size)))
        .map(PrecropLandmarks(meta, size))
    )
    if augment:
        p = p.transform(
            *GEO, columns=("video",), targets={"lmk": forebay.Role.POINTS_INDEX}
        )
    return p


class FrameLandmarks:
    """Map stage for `pipeline_frames` that adds `batch["lmk"]`.

    The frames were ingested in frame order, so each row is a global frame
    index.
    """

    def __init__(self, meta: str, size: int) -> None:
        self.lm = dict(np.load(os.path.join(meta, "landmarks.npz")))
        self.vids = [
            os.path.basename(os.path.dirname(p))
            for p in open(os.path.join(meta, "videos.txt")).read().split()
        ]
        counts = [
            len(os.listdir(os.path.join(meta, "frames", v))) for v in self.vids
        ]
        self.first = np.concatenate([[0], np.cumsum(counts)[:-1]])
        self.row_video = np.repeat(np.arange(len(self.vids)), counts)
        self.size = size

    def __call__(self, b: forebay.Batch) -> forebay.Batch:
        rows, cr = (
            b["row"],
            np.asarray(b["crop"]),
        )
        v = self.row_video[rows]
        f = rows - self.first[v]
        pts = np.stack(
            [
                [
                    self.lm[self.vids[v[i, j]]][f[i, j]]
                    for j in range(rows.shape[1])
                ]
                for i in range(rows.shape[0])
            ]
        )
        pts = forebay.geometric.crop_points(
            pts, cr, self.size, coords=forebay.Coords.INDEX
        )
        out = dict(b)
        out["lmk"] = torch.as_tensor(
            pts.astype(np.float32), device=b["image"].device
        )
        return out


def frame_units(meta: str) -> forebay.ClipUnits:
    """Make the face tracks clip units over the frame-order JPEG ingest.

    Each unit is its first row, its number of frames and its face box.
    """
    units = json.load(open(os.path.join(meta, "units.json")))
    vids = [
        os.path.basename(os.path.dirname(p))
        for p in open(os.path.join(meta, "videos.txt")).read().split()
    ]
    counts = [len(os.listdir(os.path.join(meta, "frames", v))) for v in vids]
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    f0 = [int(first[v] + round(t0 * 25)) for v, t0, _, _ in units]
    n = [int(round(t1 * 25)) - int(round(t0 * 25)) for _, t0, t1, _ in units]
    return forebay.ClipUnits(first=f0, rows=n, box=[box for *_, box in units])


def pipeline_frames(
    uri: str,
    meta: str,
    batch: int = 8,
    frames: int = 8,
    size: int = 256,
    jitter: tuple[float, float] = (0.1, 0.05),
    seed: int = 0,
    augment: bool = True,
) -> forebay.Pipeline:
    """Read the canonical loader's own data: the pre-extracted JPEG frames,
    ingested in frame order.

    The image lane reads them as clips and decodes only each face box (a
    libjpeg-turbo region decode with DCT scaling).
    """
    p = (
        forebay.Pipeline(
            forebay.Plan(
                forebay.Dataset(uri), global_batch_size=batch, seed=seed
            )
        )
        .image(clips=forebay.Clips(frames, frame_units(meta), jitter=jitter))
        .transform(forebay.Resize((size, size)))
        .map(FrameLandmarks(meta, size))
    )
    if augment:
        p = p.transform(
            *GEO, columns=("image",), targets={"lmk": forebay.Role.POINTS_INDEX}
        )
    return p
