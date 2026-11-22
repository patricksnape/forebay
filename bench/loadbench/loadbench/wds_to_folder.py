"""Extract WebDataset ImageNet shards (timm/imagenet-1k-wds: .jpg + .cls) into an ImageFolder tree,
resizing so the longer side is <= max_res at JPEG quality q (FFCV's canonical pixels).

    python -m loadbench.wds_to_folder <out root> <shard.tar>... [--max-res 500 --quality 90]
"""
import argparse
import io
import os
import tarfile
from concurrent.futures import ProcessPoolExecutor


def one_shard(args):
    path, out, m, q = args
    from PIL import Image

    n = 0
    cur = {}
    with tarfile.open(path) as tf:
        for ti in tf:
            if not ti.isfile():
                continue
            key, ext = ti.name.rsplit(".", 1)
            cur.setdefault(key, {})[ext] = tf.extractfile(ti).read()
            s = cur[key]
            if "jpg" in s and "cls" in s:
                im = Image.open(io.BytesIO(s["jpg"])).convert("RGB")
                f = m / max(im.size)
                if f < 1:
                    im = im.resize((round(im.width * f), round(im.height * f)), Image.BICUBIC)
                d = os.path.join(out, f"{int(s['cls']):04d}")
                os.makedirs(d, exist_ok=True)
                im.save(os.path.join(d, os.path.basename(key) + ".jpg"), quality=q)
                del cur[key]
                n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--max-res", type=int, default=500)
    ap.add_argument("--quality", type=int, default=90)
    a = ap.parse_args()
    with ProcessPoolExecutor(10) as ex:
        n = sum(ex.map(one_shard, [(s, a.out, a.max_res, a.quality) for s in a.shards]))
    print(n, "images ->", a.out)


if __name__ == "__main__":
    main()
