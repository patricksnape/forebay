# Joint image and video training (Wan): images are one-frame clips, videos give
# clips of the longest frame-count tier they hold, and each step is one key
# (frames, height, width) at that key's batch size, on every rank.
import os
import subprocess

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

import forebay

# A toy dataset of image rows and video rows, in one table. An image row gives
# its size and one frame; a video row's frames, rate and size come from its file.
os.makedirs("data/wan", exist_ok=True)
rows: dict[str, list] = {
    k: [] for k in ("image", "video", "frames", "width", "height", "caption")
}
for r in range(24):
    w, h = (96, 64) if r % 2 else (64, 96)
    if r % 3 == 0:  # a video of 12 to 40 frames at 10 fps
        n = (12, 20, 40)[r % 9 // 3]
        frames = np.stack(
            [
                np.full((h, w), (7 * r + 11 * k) % 200, np.uint8)
                for k in range(n)
            ]
        )
        path = os.path.abspath(f"data/wan/v{r}.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "-s",
                f"{w}x{h}",
                "-r",
                "10",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-g",
                "4",
                "-pix_fmt",
                "yuv420p",
                path,
            ],
            input=frames.tobytes(),
            check=True,
        )
        rows["video"].append(path)
        rows["image"].append(None)
        for k in ("frames", "width", "height"):
            rows[k].append(None)
    else:
        path = os.path.abspath(f"data/wan/i{r}.png")
        Image.fromarray(np.full((h, w, 3), 3 * r, np.uint8)).save(path)
        rows["image"].append(path)
        rows["video"].append(None)
        rows["frames"].append(1)
        rows["width"].append(w)
        rows["height"].append(h)
    rows["caption"].append(r)
files = {"image": forebay.index.File(), "video": forebay.index.File()}
indexed = forebay.index.table("data/wan_ds", rows, file_columns=files)

SIZES = [(64, 96), (96, 64)]
# Frames per clip, at 5 fps: a video takes the longest tier it holds.
TIERS = (17, 9)
BATCH = {
    (f, h, w): {1: 8, 9: 2, 17: 1}[f] for f in (1, *TIERS) for h, w in SIZES
}
plan = forebay.Plan(
    indexed.dataset,
    global_batch_size=8,
    seed=0,
    units=forebay.Clips(frames=TIERS, fps=5.0, column="video"),
    batching=forebay.Buckets(sizes=SIZES, batch=BATCH),
)
print("steps in epoch 0:", plan.steps(0), "samples:", plan.samples(0))

device = "cuda:0" if torch.cuda.is_available() else "cpu"
pipe = forebay.Pipeline(
    plan, forebay.Image("image"), forebay.Video("video")
).to_torch(device)

model = nn.Conv3d(3, 3, 1).to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
seen = {}
for step, batch in pipe.epoch(0):
    # [B, frames, 3, H, W]: an image step's frames is 1.
    clip = batch["video"].float() / 255
    x = clip.permute(0, 2, 1, 3, 4)  # [B, 3, frames, H, W]
    per_sample = ((model(x) - x) ** 2).mean(dim=(1, 2, 3, 4))
    # A real sample weighs one over the step's real samples (every rank's);
    # a filler weighs 0.
    weight = torch.as_tensor(
        batch["weight"], device=device, dtype=per_sample.dtype
    )
    loss = (per_sample * weight).sum()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    key = tuple(clip.shape[1:2]) + tuple(clip.shape[3:])
    seen[key] = seen.get(key, 0) + 1
print("steps per key (frames, height, width):", dict(sorted(seen.items())))
assert sum(seen.values()) == plan.steps(0)
