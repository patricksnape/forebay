"""Throughput, Wan text-to-video training input: images and clips at their 480p-area bucket (the pixel path) and
the cached latents read back in buckets (the latent path), on the GPU.

- musubi-tuner pixel path: each sample made by musubi's own functions (`load_video` of the clip's head at 16 fps,
  resized to the bucket; `resize_image_to_bucket` for an image), in a torch DataLoader at its best num_workers,
  one sample per batch (the keys of consecutive samples differ; musubi's batches come from its cache), pinned and
  moved to the GPU. This is the work musubi's cache step does per sample.
- forebay pixel path: the media plan's steps (images 4 per batch, clips 1), decoded and resized by the engines.
- forebay latent path: the cache step's rows (`[16, F', H', W']` bf16 latents and `[512, 4096]` text embeddings)
  read back in buckets. musubi's training reads its per-item `.safetensors` caches; this entry's cache is a forebay
  dataset, so only forebay's read is measured.

Samples/s: images and clips count one each (the mixture of the plan's epoch), each run 20 s after a warm-up.

python zoo/t2v_wan/bench.py DATA_DIR MUSUBI_REPO
"""

import json
import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import _bench  # noqa: E402
import forebay_loader as L  # noqa: E402

import forebay  # noqa: E402
import reference as R  # noqa: E402

root, repo = sys.argv[1:3]
primed, cache = os.path.join(root, "primed"), os.path.join(root, "latents")
_, mu = R.musubi(repo)
attrs = forebay.attributes(forebay.Dataset(primed))
keys = L.pixel_pipeline(primed)._media.keys()
tmp = tempfile.mkdtemp(prefix="t2v_wan-bench-")
files: dict[int, str] = {}
plain = forebay.Plan(forebay.Dataset(primed), global_batch_size=16, shuffle=forebay.Shuffle.NONE,
                     last=forebay.Last.PARTIAL)
for _, b in forebay.Pipeline(plain, forebay.Bytes("image", "video")).to_numpy().epoch(0):
    for row, im, vd in zip(b["row"].tolist(), b["image"], b["video"]):
        if keys[row][0]:
            files[row] = os.path.join(tmp, f"{row}.{'mp4' if keys[row][0] > 1 else 'jpg'}")
            with open(files[row], "wb") as f:
                f.write(bytes(vd if keys[row][0] > 1 else im))
rows = sorted(files)


class Musubi(torch.utils.data.Dataset):
    """One sample per item: musubi-tuner's decode and resize at the sample's key."""

    def __len__(self) -> int:
        return len(rows)

    def __getitem__(self, i: int) -> dict:
        from PIL import Image

        row = rows[i]
        f, h, w = keys[row]
        if f == 1:
            px = mu.resize_image_to_bucket(Image.open(files[row]).convert("RGB"), (w, h))[None]
        else:
            px = np.stack(mu.load_video(files[row], bucket_reso=(w, h), source_fps=float(attrs["fps"][row]),
                                        target_fps=L.FPS)[:f])
        return {"video": torch.from_numpy(np.ascontiguousarray(px)).permute(0, 3, 1, 2)}


def musubi(workers: int):
    def make():
        dl = torch.utils.data.DataLoader(Musubi(), batch_size=1, shuffle=True, num_workers=workers, pin_memory=True,
                                         prefetch_factor=2, persistent_workers=False)
        for d in dl:
            yield {"video": d["video"].cuda(non_blocking=True)}
    return make


def fb(pipe_of):
    def make():
        it = iter(pipe_of().to_torch("cuda:0"))
        try:
            yield from it
        finally:
            it.close()
    return make


if not os.path.exists(os.path.join(cache, "_forebay")):
    with open(os.path.join(root, "captions.json")) as f:
        L.cache_latents(primed, cache, json.load(f))
w, _ = _bench.best_workers(lambda n: musubi(n)(), options=(4, 8, 12), batches=40, warm=4)
_bench.compare("t2v_wan", {f"musubi-tuner decode + resize ({w} workers)": musubi(w),
                           "forebay pixel path": fb(lambda: L.pixel_pipeline(primed))}, repeats=3, batches=10**6, warm=8)
_bench.compare("t2v_wan latents", {"forebay latent path": fb(lambda: L.latent_pipeline(cache))}, repeats=3,
               batches=10**6, warm=8)
