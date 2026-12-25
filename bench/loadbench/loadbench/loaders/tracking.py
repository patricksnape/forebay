"""W7 face tracking clips (300VW): (uint8 [B, T, 3, S, S] on the GPU, float32 landmarks [B, T, 68, 2]
in output pixels). Units are 2 s windows with a face box (convert_300vw); each clip is T consecutive
frames at a random start inside its unit, cropped around the unit's box with size / shift jitter.

frames: the frame-folder pipeline most landmark codebases use (STAR AlignmentDataset style:
    cv2.imread per frame, one affine crop + resize per clip with cv2.warpAffine, landmarks mapped by
    the same matrix) in DataLoader workers.
forebay: the videos ingested to Lance (H.264, 0.5 s GOPs), the units written as an annotation set of spans with a
    box (`unit_set`), Plan(units=fb.Clips(within=UNITS)), fb.CropBox("box", jitter=...) and fb.Video(), then
    .transform(fb.Resize((224, 224))): decode + crop + resize on the GPU; landmarks gathered by batch["frame"] and
    mapped by batch["crop"].
"""
import json
import os

import numpy as np


#: The annotation set of the units on the video dataset, and the per-frame columns on the JPEG frame dataset.
UNITS = "w7_units"
FRAMES = "w7_frames"


def _units(meta):
    return json.load(open(os.path.join(meta, "units.json")))


def _box_columns(boxes):
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    return {f"box_{a}": b[:, i].tolist() for i, a in enumerate(("x0", "y0", "x1", "y1"))}


def unit_set(ds, meta):
    """Write the units (spans of a video with a face box) as the annotation set UNITS of the video dataset, once."""
    import forebay as fb

    if UNITS in fb.attributes(ds).intervals:
        return
    units = _units(meta)
    _, keys = fb.annotations.row_keys(ds)
    table = {"key": [keys[u[0]] for u in units], "t0": [u[1] for u in units], "t1": [u[2] for u in units],
             **_box_columns([u[3] for u in units])}
    ann = fb.annotations.annotate(ds, UNITS)
    ann.from_table(table, on="key", start="t0", end="t1")
    ann.commit()


def frame_units(ds, meta):
    """Write each JPEG frame row's unit (`w7_unit`: the unit's index, or -1 - video for frames after a video's last
    unit) and the unit's box as the annotation set FRAMES of the frame dataset (rows in frame order), once."""
    import forebay as fb

    if "w7_unit" in fb.attributes(ds):
        return
    units = _units(meta)
    vids = [os.path.basename(os.path.dirname(p)) for p in open(os.path.join(meta, "videos.txt")).read().split()]
    counts = [len(os.listdir(os.path.join(meta, "frames", v))) for v in vids]
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    unit = np.repeat(-1.0 - np.arange(len(vids)), counts)
    box = np.full((len(unit), 4), np.nan)
    for i, (v, t0, t1, b) in enumerate(units):
        a, z = int(first[v] + round(t0 * 25)), int(first[v] + round(t1 * 25))
        unit[a:z], box[a:z] = i, b
    _, keys = fb.annotations.row_keys(ds)
    ann = fb.annotations.annotate(ds, FRAMES)
    ann.from_table({"key": list(keys), "w7_unit": unit.tolist(), **_box_columns(box)}, on="key",
                   columns={c: fb.annotations.Numeric() for c in ("w7_unit", "box_x0", "box_y0", "box_x1", "box_y1")})
    ann.commit()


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
            decode: str = "nvdec", cpu_threads: int | None = None, endpoint: str | None = None):
    import torch
    import forebay as fb

    vids = [os.path.basename(os.path.dirname(p)) for p in open(os.path.join(meta, "videos.txt")).read().split()]
    lm = dict(np.load(os.path.join(meta, "landmarks.npz")))
    ds = fb.Dataset(uri, endpoint=endpoint)
    unit_set(ds, meta)
    clips = fb.Clips(frames=frames, stride=1, within=UNITS)
    pipe = (fb.Pipeline(fb.Plan(ds, global_batch_size=batch, units=clips), fb.Video(decode=fb.VideoDecode(decode)))
            .transform(fb.CropBox("box", jitter=tuple(jitter)), fb.Resize((size, size))).to_torch("cuda:0", tuning=fb.Tuning(video=fb.tuning.Video(cpu_decoders=cpu_threads))))
    for _, b in pipe.steps():
        fr, cr = b["frame"].numpy(), b["crop"].numpy()
        pts = np.stack([lm[vids[r]][np.clip(fr[i], 0, len(lm[vids[r]]) - 1)] for i, r in enumerate(b["row"])])
        pts = (pts - cr[:, None, None, :2]) * (size / cr[:, None, None, 2:3])
        yield b["video"], torch.from_numpy(pts.astype(np.float32))


def jpeg_pipeline(uri: str, meta: str, batch: int = 8, frames: int = 8, size: int = 256, jitter=(0.1, 0.05),
                  dct_scaling: bool = True, endpoint: str | None = None, **plan):
    """The pipeline of `forebay_jpeg`, before its output: clips of each unit's frames, cropped to its box. `plan`:
    more `fb.Plan` arguments (a window, a shuffle)."""
    import forebay as fb

    ds = fb.Dataset(uri, endpoint=endpoint)
    frame_units(ds, meta)
    clips = fb.Clips(frames=frames, group="w7_unit")
    return (fb.Pipeline(fb.Plan(ds, global_batch_size=batch, where="w7_unit >= 0", units=clips, **plan),
                        fb.Image(dct_scaling=dct_scaling))
            .transform(fb.CropBox("box", jitter=tuple(jitter)), fb.Resize((size, size) if isinstance(size, int) else size)))


def forebay_jpeg(uri: str, meta: str, batch: int = 8, frames: int = 8, size: int = 256, jitter=(0.1, 0.05),
                 threads: int = 10, dct_scaling: bool = True, endpoint: str | None = None, lookahead: int = 4, io_limit: int = 16):
    """The JPEG frames themselves in Lance (forebay.ingest.images(seed=None): rows in frame order),
    through the image lane's clip mode: only each face box is decoded (libjpeg-turbo region + DCT
    scaling), resized on the GPU."""
    import torch
    import forebay as fb

    vids = [os.path.basename(os.path.dirname(p)) for p in open(os.path.join(meta, "videos.txt")).read().split()]
    lm = dict(np.load(os.path.join(meta, "landmarks.npz")))
    counts = [len(os.listdir(os.path.join(meta, "frames", v))) for v in vids]
    first = np.concatenate([[0], np.cumsum(counts)[:-1]])
    row_video = np.repeat(np.arange(len(vids)), counts)
    pipe = (jpeg_pipeline(uri, meta, batch, frames, size, jitter, dct_scaling, endpoint)
            .to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=threads, lookahead=lookahead), io=fb.tuning.IO(io_limit=io_limit))))
    for _, b in pipe.steps():
        rows, cr = b["row"], b["crop"].numpy()
        v = row_video[rows]
        f = rows - first[v]
        pts = np.stack([[lm[vids[v[i, j]]][f[i, j]] for j in range(rows.shape[1])] for i in range(rows.shape[0])])
        pts = (pts - cr[..., None, :2]) * (size / cr[..., None, 2:3])
        yield b["image"], torch.from_numpy(pts.astype(np.float32))


def forebay_precrop(uri: str, meta: str, batch: int = 8, frames: int = 8, size: int = 256, jitter=(0.1, 0.05),
                    decode: str = "nvdec", cpu_threads: int | None = None, endpoint: str | None = None):
    """Each unit pre-cut as its own small video around its face (precrop_300vw: 1.2x the box at
    308^2); one unit per video, the box is the centred square, jittered and cropped on the GPU."""
    import json as _json

    import torch
    import forebay as fb

    pc = _json.load(open(os.path.join(meta, "precrop.json")))
    side, pu = pc["side"], pc["units"]
    vids = [os.path.basename(os.path.dirname(p)) for p in open(os.path.join(meta, "videos.txt")).read().split()]
    lm = dict(np.load(os.path.join(meta, "landmarks.npz")))
    b0 = side / 1.2
    box = ((side - b0) / 2, (side - b0) / 2, (side + b0) / 2, (side + b0) / 2)
    ds = fb.Dataset(uri, endpoint=endpoint)
    if "box_x0" not in fb.attributes(ds):  # (the same box on every row, once)
        _, keys = fb.annotations.row_keys(ds)
        ann = fb.annotations.annotate(ds, "w7_precrop")
        ann.from_table({"key": list(keys), **_box_columns([box] * len(keys))}, on="key")
        ann.commit()
    clips = fb.Clips(frames=frames, stride=1)
    pipe = (fb.Pipeline(fb.Plan(ds, global_batch_size=batch, units=clips), fb.Video(decode=fb.VideoDecode(decode)))
            .transform(fb.CropBox("box", jitter=tuple(jitter)), fb.Resize((size, size))).to_torch("cuda:0", tuning=fb.Tuning(video=fb.tuning.Video(cpu_decoders=cpu_threads))))
    for _, b in pipe.steps():
        fr, cr = b["frame"].numpy(), b["crop"].numpy()
        pts = []
        for i, r in enumerate(b["row"]):
            v, f0, n, (X0, Y0, S) = pu[r]
            src = lm[vids[v]][f0 + np.clip(fr[i], 0, n - 1)]
            pts.append((src - [X0, Y0]) * (side / S))
        pts = (np.stack(pts) - cr[:, None, None, :2]) * (size / cr[:, None, None, 2:3])
        yield b["video"], torch.from_numpy(pts.astype(np.float32))
