"""Copy an ImageFolder with every image resized so its longer side is <= max_res, JPEG quality q
(the same pixels FFCV's canonical conversion keeps), so all loaders can read equal data.

    python -m loadbench.resize_folder <src root> <dst root> [--max-res 500 --quality 90]
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor


def one(args):
    src, dst, m, q = args
    from PIL import Image

    im = Image.open(src).convert("RGB")
    s = m / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    im.save(dst, quality=q)
    return im.size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--max-res", type=int, default=500)
    ap.add_argument("--quality", type=int, default=90)
    a = ap.parse_args()
    jobs = [(os.path.join(r, f), os.path.join(a.dst, os.path.relpath(os.path.join(r, f), a.src)), a.max_res, a.quality)
            for r, _, fs in os.walk(a.src) for f in fs]
    with ProcessPoolExecutor(10) as ex:
        sizes = list(ex.map(one, jobs, chunksize=64))
    print(len(sizes), "images; mean size", sum(w for w, h in sizes) / len(sizes), "x", sum(h for w, h in sizes) / len(sizes))


if __name__ == "__main__":
    main()
