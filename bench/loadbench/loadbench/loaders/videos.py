"""Video clip loaders on a folder of mp4s. Contract: (uint8 [B, T, 3, H, W], int64 labels).

videomae: the VideoMAE V2 fine-tune loader's decode path (dataset/datasets.py `load_video`: decord
    VideoReader(num_threads=1, ctx=cpu), a random window of clip_len * frame_sample_rate frames,
    `get_batch` of clip_len evenly spaced indices) in DataLoader workers with pin_memory, as
    scripts/finetune/vit_b_k400_ft.sh runs it (batch 16, workers 10). Augmentation (short-side resize,
    RRC, RandAug, erasing) is replaced by a plain resize to `size` x `size`, the same output work
    forebay does; `augment=True` keeps the canonical spatial_sampling crop + resize instead.
torchcodec_cpu: the same sampling with torchcodec's CPU decoder (get_frames_at) in workers.
torchcodec_cuda: torchcodec on NVDEC in the main process (CUDA in DataLoader workers needs spawn and
    one context per worker; the torchcodec docs decode in the main process), resize on the GPU.
"""

from __future__ import annotations

import glob
import os


def _s3(endpoint):
    import boto3

    return boto3.client("s3", endpoint_url=endpoint)


def _files(root, endpoint=None):
    if root.startswith("s3://"):
        bucket, prefix = root[5:].split("/", 1)
        keys, tok = [], None
        cl = _s3(endpoint)
        while True:
            r = cl.list_objects_v2(Bucket=bucket, Prefix=prefix, **({"ContinuationToken": tok} if tok else {}))
            keys += [f"s3://{bucket}/{o['Key']}" for o in r.get("Contents", []) if o["Key"].endswith(".mp4")]
            if not r.get("IsTruncated"):
                return sorted(keys)
            tok = r["NextContinuationToken"]
    fs = sorted(glob.glob(os.path.join(root, "**", "*.mp4"), recursive=True))
    if not fs:
        raise FileNotFoundError(f"no mp4 under {root}")
    return fs


def _indices(length, clip_len, rate, rng):
    """VideoMAE V2 train sampling (num_segment=1)."""
    import numpy as np

    converted = clip_len * rate
    if length <= converted:
        idx = np.linspace(0, length, num=max(length // rate, 1))
        idx = np.concatenate((idx, np.ones(clip_len - len(idx)) * length))
        return np.clip(idx, 0, length - 1).astype(np.int64)[:clip_len]
    end = rng.integers(converted, length)
    idx = np.linspace(end - converted, end, num=clip_len)
    return np.clip(idx, end - converted, end - 1).astype(np.int64)


def _resize(frames_thwc, size):
    """uint8 [T, H, W, 3] -> uint8 [T, 3, size, size] (bilinear, antialiased like PIL)."""
    import torch
    import torch.nn.functional as F

    x = frames_thwc.permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
    return x.round_().clamp_(0, 255).to(torch.uint8)


class _Clips:
    def __init__(self, root, frames, rate, size, backend, augment, endpoint=None):
        self.files, self.frames, self.rate, self.size = _files(root, endpoint), frames, rate, size
        self.backend, self.augment, self.endpoint, self._cl = backend, augment, endpoint, None

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        import numpy as np
        import torch

        torch.set_num_threads(1)
        rng = np.random.default_rng()
        f = self.files[i]
        if f.startswith("s3://"):
            # VideoMAE V2's petrel path: the whole object into memory, decord over a BytesIO.
            import io

            if self._cl is None:
                self._cl = _s3(self.endpoint)
            bucket, key = f[5:].split("/", 1)
            f = io.BytesIO(self._cl.get_object(Bucket=bucket, Key=key)["Body"].read())
        if self.backend == "decord":
            import decord

            vr = decord.VideoReader(f, num_threads=1, ctx=decord.cpu(0))
            idx = _indices(len(vr), self.frames, self.rate, rng)
            vr.seek(0)
            buf = torch.from_numpy(vr.get_batch(list(idx)).asnumpy())  # [T, H, W, 3]
        else:
            from torchcodec.decoders import VideoDecoder

            d = VideoDecoder(f, device="cpu", seek_mode="approximate", num_ffmpeg_threads=1)
            idx = _indices(d.metadata.num_frames, self.frames, self.rate, rng)
            buf = d.get_frames_at(idx.tolist()).data.permute(0, 2, 3, 1)  # [T, H, W, 3]
        if self.augment:
            # VideoMAE V2 spatial_sampling (train): short side jitter 256-320, random 224 crop, flip.
            import torch.nn.functional as F

            x = buf.permute(0, 3, 1, 2).float()
            s = int(rng.integers(256, 321))
            h, w = x.shape[-2:]
            nh, nw = (s, int(w * s / h)) if h < w else (int(h * s / w), s)
            x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
            y0, x0 = rng.integers(0, nh - self.size + 1), rng.integers(0, nw - self.size + 1)
            x = x[..., y0:y0 + self.size, x0:x0 + self.size]
            if rng.random() < 0.5:
                x = x.flip(-1)
            out = x.round_().clamp_(0, 255).to(torch.uint8)
        else:
            out = _resize(buf, self.size)
        return out, 0


def _loader(root, batch, frames, rate, size, workers, backend, augment, endpoint=None):
    import torch

    ds = _Clips(root, frames, rate, size, backend, augment, endpoint)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, num_workers=workers, pin_memory=True,
                                     drop_last=True, persistent_workers=True, prefetch_factor=4)
    while True:
        for x, y in dl:
            yield x, y


def videomae(root: str, batch: int = 16, frames: int = 16, rate: int = 4, size: int = 224, workers: int = 10,
             augment: bool = False, endpoint: str | None = None):
    return _loader(root, batch, frames, rate, size, workers, "decord", augment, endpoint)


def torchcodec_cpu(root: str, batch: int = 16, frames: int = 16, rate: int = 4, size: int = 224, workers: int = 10):
    return _loader(root, batch, frames, rate, size, workers, "torchcodec", False)


def torchcodec_cuda(root: str, batch: int = 16, frames: int = 16, rate: int = 4, size: int = 224):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torchcodec.decoders import VideoDecoder

    files = _files(root)
    rng = np.random.default_rng(0)
    while True:
        order = rng.permutation(len(files))
        for start in range(0, len(files) - batch + 1, batch):
            clips = []
            for i in order[start:start + batch]:
                d = VideoDecoder(files[i], device="cuda", seek_mode="approximate")
                idx = _indices(d.metadata.num_frames, frames, rate, rng)
                x = d.get_frames_at(idx.tolist()).data.float()  # [T, 3, H, W] on the GPU
                x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
                clips.append(x.round_().clamp_(0, 255).to(torch.uint8))
            yield torch.stack(clips), torch.zeros(batch, dtype=torch.int64, device="cuda")


# --- Open-Sora (2.0) text-to-video loader: opensora/datasets/read_video.py `read_video_av` decodes the
# whole video to RGB with PyAV, `temporal_random_crop` takes num_frames at sampling_interval, then the
# bucket's resize_crop transform; batches come from a bucket sampler (one (frames, H, W) per batch).
# Mirrored here with the canonical stage-1 shape for 33 frames at 256px (batch 12), aspect buckets.

OPENSORA_BUCKETS = [(256, 256), (192, 336), (336, 192)]


def _bucket_of(w, h, buckets):
    import math

    a = math.log(w / h)
    return min(range(len(buckets)), key=lambda i: abs(a - math.log(buckets[i][1] / buckets[i][0])))


class _OpenSora:
    def __init__(self, root, frames, interval, buckets):
        self.files, self.frames, self.interval, self.buckets = _files(root), frames, interval, buckets

    def __len__(self):
        return len(self.files)

    def __getitem__(self, key):
        import av
        import numpy as np
        import torch
        import torch.nn.functional as F

        torch.set_num_threads(1)
        i, b = key
        with av.open(self.files[i]) as c:
            # read_video_av: every frame of the video, as RGB.
            vframes = np.stack([fr.to_rgb().to_ndarray() for fr in c.decode(video=0)])
        n = len(vframes)
        span = (self.frames - 1) * self.interval + 1
        s = np.random.randint(0, max(n - span, 0) + 1)
        idx = np.clip(np.arange(s, s + span, self.interval), 0, n - 1)
        x = torch.from_numpy(vframes[idx]).permute(0, 3, 1, 2).float()  # T C H W
        th, tw = self.buckets[b]
        h, w = x.shape[-2:]
        r = max(th / h, tw / w)  # resize_crop: scale to cover, centre crop
        x = F.interpolate(x, size=(max(th, round(h * r)), max(tw, round(w * r))), mode="bilinear",
                          antialias=True, align_corners=False)
        y0, x0 = (x.shape[-2] - th) // 2, (x.shape[-1] - tw) // 2
        return x[..., y0:y0 + th, x0:x0 + tw].round_().clamp_(0, 255).to(torch.uint8), b


class _BucketBatches:
    """Shuffled batches of one bucket each (the Open-Sora VariableVideoBatchSampler role)."""

    def __init__(self, files, buckets, batch, seed=0):
        import av

        self.batch, self.seed = batch, seed
        self.of = []
        for f in files:
            with av.open(f) as c:
                s = c.streams.video[0]
                self.of.append(_bucket_of(s.width, s.height, buckets))

    def __iter__(self):
        import random

        rng = random.Random(self.seed)
        self.seed += 1
        per = {}
        order = list(range(len(self.of)))
        rng.shuffle(order)
        for i in order:
            q = per.setdefault(self.of[i], [])
            q.append((i, self.of[i]))
            if len(q) == self.batch:
                yield list(q)
                q.clear()

    def __len__(self):
        return len(self.of) // self.batch


def opensora(root: str, batch: int = 12, frames: int = 33, interval: int = 1, workers: int = 10):
    import torch

    ds = _OpenSora(root, frames, interval, OPENSORA_BUCKETS)
    dl = torch.utils.data.DataLoader(ds, batch_sampler=_BucketBatches(ds.files, OPENSORA_BUCKETS, batch),
                                     num_workers=workers, pin_memory=True, persistent_workers=True,
                                     prefetch_factor=2, collate_fn=lambda xs: (torch.stack([x for x, _ in xs]),
                                                                               torch.tensor([b for _, b in xs])))
    while True:
        for x, b in dl:
            yield x, b
