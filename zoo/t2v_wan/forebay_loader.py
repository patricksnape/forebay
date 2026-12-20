"""Wan text-to-video training input in forebay: joint image and video batches (the pixel path), the cache step
that writes each sample's latent and text embedding once, and the cached rows read back in buckets (the latent
path).

Both paths are planned by one plan over the dataset's manifest, `forebay.Clips(frames=TIERS, fps=FPS)` with
`forebay.Buckets(sizes=..., batch=...)`: a video row is one clip of the longest frame-count tier its frames hold at
16 fps (shorter videos are not used), an image row is a one-frame clip, and each sample takes the 480p-area bucket
nearest its width / height, as musubi-tuner's `BucketSelector` does. A batch is one key (frames, height, width), of that key's batch size: musubi-tuner's
per-dataset batch sizes (images 4, clips 1). The pixel path reads it with `forebay.Image` and `forebay.Video`, the
latent path with `forebay.Tensor`.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

import forebay

if TYPE_CHECKING:
    import torch

#: Wan's frame counts (4k + 1), longest first: a clip has the longest its video holds.
TIERS = (81, 49, 33, 17)
#: Wan's frame rate.
FPS = 16.0
#: The bucket area (Wan 2.1 480p) and the multiple every side is rounded down to.
AREA, STEP = (832, 480), 16
#: Latent channels, and the VAE's temporal and spatial strides.
CHANNELS, T_STRIDE, S_STRIDE = 16, 4, 8
#: The text embedding's width (umT5-XXL) and the most tokens kept.
TEXT_DIM, TEXT_MAX = 4096, 512
#: Batch size per rank: images, clips (musubi-tuner's image and video datasets).
IMAGE_BATCH, CLIP_BATCH = 4, 1


def buckets(
    area: tuple[int, int] = AREA, step: int = STEP
) -> tuple[tuple[int, int], ...]:
    """The bucket sizes `(height, width)` of musubi-tuner's `BucketSelector` for Wan at `area`: widths from half the
    area's square root to the root in `step`s, each with the height that keeps the area, both ways round."""
    total = area[0] * area[1]
    root = int(math.sqrt(total))
    out = set()
    for w in range((root // 2) // step * step, root + step, step):
        h = (total // w) // step * step
        out |= {(h, w), (w, h)}
    return tuple(sorted(out, key=lambda hw: (hw[1], hw[0])))


def batch_table(
    sizes: tuple[tuple[int, int], ...],
) -> dict[tuple[int, int, int], int]:
    """Each key's batch size per rank."""
    return {
        (f, h, w): IMAGE_BATCH if f == 1 else CLIP_BATCH
        for f in (1, *TIERS)
        for h, w in sizes
    }


def plan(
    dataset_dir: str,
    seed: int = 0,
    world: int = 1,
    rank: int = 0,
    last: forebay.Last = forebay.Last.WRAP,
    cached: bool = False,
) -> forebay.Plan:
    """The plan of image and clip samples over a dataset of image and video rows, or of cached rows (`cached`:
    their frames are a tier already, their size a bucket's, recorded by the latent column)."""
    sizes = buckets()
    return forebay.Plan(
        forebay.Dataset(dataset_dir),
        global_batch_size=8 * world,
        world_size=world,
        rank=rank,
        seed=seed,
        last=last,
        units=forebay.Clips(
            frames=TIERS, fps=None if cached else FPS, column="video"
        ),
        batching=forebay.Buckets(
            sizes=sizes,
            batch=batch_table(sizes),
            # musubi-tuner's BucketSelector: the nearest width / height.
            metric=forebay.BucketMetric.ASPECT,
            column="latent" if cached else None,
        ),
    )


def pixel_pipeline(
    dataset_dir: str,
    seed: int = 0,
    world: int = 1,
    rank: int = 0,
    last: forebay.Last = forebay.Last.WRAP,
) -> forebay.Pipeline:
    """Images and clips at their bucket's size (resized to cover it, centre cropped): `batch["video"]` is
    `[B, frames, 3, H, W]` uint8, an image step's frames 1."""
    return forebay.Pipeline(
        plan(dataset_dir, seed, world, rank, last),
        forebay.Image("image"),
        forebay.Video("video"),
    )


def latent_lengths(
    frames: int, height: int, width: int
) -> tuple[int, int, int]:
    """A Wan VAE latent's frames, height and width for a sample of `frames` x `height` x `width` pixels."""
    return (frames - 1) // T_STRIDE + 1, height // S_STRIDE, width // S_STRIDE


#: The cached rows' latent and text embedding: the latent's frames, height and width vary with the key.
LATENT = forebay.Tensor(
    "latent",
    dtype=forebay.DType.BFLOAT16,
    shape=(CHANNELS, None, None, None),
    sizes=("lat_f", "lat_h", "lat_w"),
)
TEXT = forebay.Tensor(
    "t5",
    dtype=forebay.DType.BFLOAT16,
    shape=(TEXT_MAX, TEXT_DIM),
    pad=TEXT_MAX,
)


def latent_pipeline(
    cache_dir: str,
    seed: int = 0,
    world: int = 1,
    rank: int = 0,
    last: forebay.Last = forebay.Last.WRAP,
) -> forebay.Pipeline:
    """The cached rows in buckets: `batch["latent"]` is `[B, 16, F', H', W']` bf16 of the step's key, `batch["t5"]`
    `[B, 512, 4096]` bf16 with `batch["t5_len"]`."""
    return forebay.Pipeline(
        plan(cache_dir, seed, world, rank, last, cached=True), LATENT, TEXT
    )


def stand_in_vae(clip: torch.Tensor) -> torch.Tensor:
    """A deterministic stand-in for Wan's VAE encoder (`[B, F, 3, H, W]` uint8 -> `[B, 16, F', H', W']` bf16): the
    first frame alone, then each run of four, averaged in 8 x 8 patches; channel c is colour c % 3 raised to the
    power 1 + c // 3. The real encoder (Wan2.1_VAE.pth) needs 8 GB of VRAM for 81 x 480p; the cache step's I/O is
    what this entry checks."""
    import torch

    x = clip.float().div_(255)
    b, f, c, h, w = x.shape
    first = x[:, :1]
    rest = (
        x[:, 1:].reshape(b, (f - 1) // T_STRIDE, T_STRIDE, c, h, w).mean(2)
        if f > 1
        else x[:, :0]
    )
    t = torch.cat([first, rest], 1)  # [B, F', 3, H, W]
    t = torch.nn.functional.avg_pool2d(t.flatten(0, 1), S_STRIDE).unflatten(
        0, (b, -1)
    )  # [B, F', 3, H', W']
    t = t.permute(0, 2, 1, 3, 4)  # [B, 3, F', H', W']
    chans = [t[:, k % 3].pow(1 + k // 3) for k in range(CHANNELS)]
    return torch.stack(chans, 1).to(torch.bfloat16)


def stand_in_text(caption: str, row: int) -> np.ndarray:
    """A stand-in umT5 embedding: one row of 4096 per word (at most 512), seeded by the row."""
    import ml_dtypes

    n = max(1, min(TEXT_MAX, len(caption.split())))
    return (
        np.random.default_rng(row)
        .standard_normal((n, TEXT_DIM), np.float32)
        .astype(ml_dtypes.bfloat16)
    )


def cache_latents(
    dataset_dir: str, out_dir: str, captions: list[str], device: str = "cuda:0"
) -> None:
    """The cache step: one epoch of the pixel path in plan order, each sample's stand-in latent and text embedding
    written as a row of `out_dir` (musubi-tuner's `cache_latents` + `cache_text_encoder_outputs`).

    Each row records the sample's key (`frames`, `width`, `height`), its latent's lengths (`lat_f`, `lat_h`,
    `lat_w`), the latent (stored flat) and its sum, the text embedding and its length, and the dataset row.
    `captions`: each caption, by the row of the dataset's source (its `source_row`, for a primed dataset)."""
    import os

    import ml_dtypes

    from forebay import writer

    if os.path.exists(os.path.join(out_dir, "_forebay")):
        return
    a = forebay.attributes(forebay.Dataset(dataset_dir))
    source = (
        np.asarray(a["source_row"], np.int64)
        if "source_row" in a
        else np.arange(len(a["frames"]))
    )
    pipe = pixel_pipeline(dataset_dir, last=forebay.Last.PARTIAL).to_torch(
        device
    )
    schema = {
        k: np.int64
        for k in (
            "width",
            "height",
            "frames",
            "lat_f",
            "lat_h",
            "lat_w",
            "source_row",
            "t5_len",
        )
    }
    schema |= {
        "latent_sum": np.float64,
        "latent": writer.Tensor(forebay.DType.BFLOAT16, (None,)),
        "t5": writer.Tensor(forebay.DType.BFLOAT16, (None, TEXT_DIM)),
    }
    with writer.Writer(out_dir, schema) as w:
        for _, b in pipe.epoch(0):
            lat = stand_in_vae(b["video"]).float().cpu().numpy()
            f, h, wd = b["frames"], *b["video"].shape[-2:]
            for i, (r, real) in enumerate(
                zip(b["row"].tolist(), b["real"].tolist())
            ):
                if not real:
                    continue
                x = lat[i].astype(ml_dtypes.bfloat16)
                text = stand_in_text(captions[int(source[r])], r)
                w.write(
                    {
                        "width": [wd],
                        "height": [h],
                        "frames": [f],
                        "lat_f": [x.shape[1]],
                        "lat_h": [x.shape[2]],
                        "lat_w": [x.shape[3]],
                        "source_row": [r],
                        "latent_sum": [float(x.astype(np.float64).sum())],
                        "latent": [x.reshape(-1)],
                        "t5_len": [len(text)],
                        "t5": [text],
                    }
                )
