# Toy annotated images under data/shapes/: 64 images of 128 x 128, each a
# coloured rectangle on a grid with three of its corners marked.
# data/shapes/annot.npz holds each image's box, three corner points, class and
# mask. The images are indexed as the dataset data/shapes/ds, with the columns
# image, label, width and height, and each image's mask (a PNG of labels 0 and
# 1) and corner points (3 x 2 float32) as the columns mask and points.
import os

import numpy as np
from PIL import Image, ImageDraw

import forebay

rng = np.random.default_rng(1)
N, S = 64, 128
for sub in ("shape", "mask", "points"):
    os.makedirs(f"data/shapes/images/{sub}", exist_ok=True)
boxes, points, masks, labels = [], [], [], []
for i in range(N):
    bg = tuple(int(v) for v in rng.integers(150, 235, 3))
    im = Image.new("RGB", (S, S), bg)
    d = ImageDraw.Draw(im)
    for k in range(0, S, 16):  # a grid makes warps visible
        d.line([(k, 0), (k, S)], fill=(255, 255, 255), width=1)
        d.line([(0, k), (S, k)], fill=(255, 255, 255), width=1)
    w, h = (int(v) for v in rng.integers(36, 72, 2))
    x0, y0 = int(rng.integers(8, S - w - 8)), int(rng.integers(8, S - h - 8))
    d.rectangle(
        [x0, y0, x0 + w, y0 + h],
        fill=tuple(int(v) for v in rng.integers(20, 120, 3)),
    )
    # top-left, top-right, bottom-left
    corners = [(x0, y0), (x0 + w, y0), (x0, y0 + h)]
    for (px, py), c in zip(corners, ((255, 0, 0), (0, 200, 0), (0, 0, 255))):
        d.ellipse([px - 4, py - 4, px + 4, py + 4], fill=c)
    im.save(f"data/shapes/images/shape/{i:03d}.jpg", quality=95)
    m = np.zeros((S, S), np.uint8)
    m[y0 : y0 + h + 1, x0 : x0 + w + 1] = 1
    masks.append(m)
    boxes.append([x0, y0, x0 + w + 1, y0 + h + 1])
    # pixel centres, in continuous coordinates
    points.append(np.array(corners, np.float32) + 0.5)
    Image.fromarray(m).save(f"data/shapes/images/mask/{i:03d}.png")
    points[-1].tofile(f"data/shapes/images/points/{i:03d}.f32")
    labels.append(i % 4)

np.savez(
    "data/shapes/annot.npz",
    boxes=np.array(boxes, np.float32),
    points=np.stack(points),
    masks=np.stack(masks),
    cls=np.array(labels, np.int64),
)
rows = {
    "image": [
        os.path.abspath(f"data/shapes/images/shape/{i:03d}.jpg")
        for i in range(N)
    ],
    "label": labels,
    "width": [S] * N,
    "height": [S] * N,
    "mask": [
        os.path.abspath(f"data/shapes/images/mask/{i:03d}.png")
        for i in range(N)
    ],
    "points": [
        os.path.abspath(f"data/shapes/images/points/{i:03d}.f32")
        for i in range(N)
    ],
}
files = {c: forebay.index.File() for c in ("image", "mask", "points")}
forebay.index.table("data/shapes/ds", rows, file_columns=files)
