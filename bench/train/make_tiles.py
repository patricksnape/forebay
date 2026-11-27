"""The same images as single JPEGs and as k x k tiles (for the engine benchmark): N images from an ImageFolder
root, centre-cropped and resized to CELL x CELL (a multiple of 16: whole 4:2:0 MCUs, so no DCT block spans two
images), baseline 4:2:0 JPEG at quality 90.

  python bench/train/make_tiles.py ROOT OUT [--n 1536 --cell 256 --ks 1,2,4,8]   -> OUT/k{K}/*.jpg"""
import argparse
import os
import random

from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=1536)
    ap.add_argument("--cell", type=int, default=256)
    ap.add_argument("--ks", default="1,2,4,8")
    a = ap.parse_args()
    assert a.cell % 16 == 0
    files = sorted(os.path.join(d, f) for d, _, fs in os.walk(a.root) for f in fs if f.lower().endswith(".jpeg") or
                   f.lower().endswith(".jpg"))
    random.Random(0).shuffle(files)
    cells = []
    for f in files[:a.n]:
        im = Image.open(f).convert("RGB")
        s = min(im.size)
        x, y = (im.size[0] - s) // 2, (im.size[1] - s) // 2
        cells.append(im.crop((x, y, x + s, y + s)).resize((a.cell, a.cell), Image.BILINEAR))
    for k in (int(v) for v in a.ks.split(",")):
        d = os.path.join(a.out, f"k{k}")
        os.makedirs(d, exist_ok=True)
        for t in range(len(cells) // (k * k)):
            tile = Image.new("RGB", (k * a.cell, k * a.cell))
            for i in range(k * k):
                tile.paste(cells[t * k * k + i], ((i % k) * a.cell, (i // k) * a.cell))
            tile.save(os.path.join(d, f"{t:05d}.jpg"), quality=90, subsampling=2, progressive=False)
        print(f"k{k}: {len(cells) // (k * k)} tiles of {k * a.cell}^2", flush=True)


if __name__ == "__main__":
    main()
