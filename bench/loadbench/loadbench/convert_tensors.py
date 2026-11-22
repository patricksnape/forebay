"""Synthetic precomputed-latent dataset (video-generation style), in three formats.

Each sample: `latent` bf16 [16, 21, 60, 104] (Wan-VAE latent of 81 frames at 480p, 4.2 MB) and
`text` bf16 [512, 4096] (T5 embedding, 4.2 MB). Formats: one safetensors file per sample (musubi-tuner /
finetrainers caches), MDS shards, WebDataset tars.

    python -m loadbench.convert_tensors <out dir> [--n 1200]
"""
from __future__ import annotations

import argparse
import io
import os
import tarfile

SHAPES = {"latent": (16, 21, 60, 104), "text": (512, 4096)}


def main():
    import torch
    from safetensors.torch import save, save_file
    from streaming import MDSWriter

    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--shard-mb", type=int, default=256)
    a = ap.parse_args()
    g = torch.Generator().manual_seed(0)
    os.makedirs(f"{a.out}/st", exist_ok=True)
    os.makedirs(f"{a.out}/wds", exist_ok=True)
    tf, shard, size = None, 0, 0
    with MDSWriter(out=f"{a.out}/mds", columns={"latent": "bytes", "text": "bytes"},
                   size_limit=a.shard_mb << 20) as w:
        for i in range(a.n):
            t = {k: torch.randn(s, generator=g).to(torch.bfloat16) for k, s in SHAPES.items()}
            save_file(t, f"{a.out}/st/{i:06d}.safetensors")
            raw = {k: v.view(torch.uint8).numpy().tobytes() for k, v in t.items()}
            w.write(raw)
            if tf is None or size > a.shard_mb << 20:
                if tf:
                    tf.close()
                tf = tarfile.open(f"{a.out}/wds/shard-{shard:05d}.tar", "w")
                shard, size = shard + 1, 0
            for k, b in raw.items():
                ti = tarfile.TarInfo(f"{i:08d}.{k}")
                ti.size = len(b)
                tf.addfile(ti, io.BytesIO(b))
                size += len(b)
    tf.close()
    print(f"{a.n} samples -> {a.out}/{{st,mds,wds}} ({shard} wds shards)")


if __name__ == "__main__":
    main()
