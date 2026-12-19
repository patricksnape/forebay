"""Throughput, AVA-256 decoder training input (8 cameras of one capture, B 16): the official
SingleCaptureDataset in a torch DataLoader (best num_workers; pillow-avif decode, PLY parse) vs
forebay on the capture as-is (AVIF in its zips, libdav1d) vs forebay primed for the pipeline + tuned.
All deliver the camera image [B, 3, 1024, 667], average texture [B, 3, 1024, 1024] and vertices
[B, 7306, 3] (float32) on the GPU.
python zoo/ava256/bench.py CAPTURE_DECODER_DIR INDEX_DIR BAKE_DIR"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import _bench  # noqa: E402
import forebay_loader as L  # noqa: E402
import reference as R  # noqa: E402

cap, index_dir, bake_dir = (sys.argv[1:4] + [None] * 3)[:3]
B = 16
cams = sorted(f[3:-4] for f in os.listdir(os.path.join(cap, "image")) if f.endswith(".zip")) if cap else []


def canonical(workers):
    sys.path.insert(0, R.REPO)
    from data.ava_dataset import none_collate_fn

    ds = R.dataset(cap, cams)
    dl = torch.utils.data.DataLoader(ds, batch_size=B, shuffle=True, num_workers=workers, pin_memory=True,
                                     drop_last=True, collate_fn=none_collate_fn, prefetch_factor=2,
                                     timeout=120)  # (dead spawn workers would otherwise hang the parent)

    def gen():
        while True:
            for b in dl:
                if b is None:
                    continue
                yield (b["image"].cuda(non_blocking=True), b["avgtex"].cuda(non_blocking=True),
                       b["verts"].cuda(non_blocking=True))
    return gen()


def forebay_run(pipe):
    def gen():
        it = iter(pipe.to_torch("cuda:0"))
        try:
            for _, b in it:
                _bench._check(b)
                yield b["image"], b["avgtex"], b["verts"]
        finally:
            it.close()
    return gen


if __name__ == "__main__":  # (the official module sets multiprocessing to spawn: workers import this file)
    asis = L.pipeline(index_dir, cap, cams, batch=B)
    # (each sample is ~30 MB of float32 arrays: 16 x prefetch 2 x workers in shared memory; 12 workers
    # needed > 11 GB, and 6 plus forebay pushed the session into systemd-oomd: the sweep stops at 4)
    w, _ = _bench.best_workers(canonical, options=(2, 4), batches=20, warm=4)
    # (the map stage takes torch tensors: prime the pipeline as it trains, on the GPU)
    primed = _bench.primed(asis.to_torch("cuda:0"), bake_dir)
    _bench.warm(cap, bake_dir)
    _bench.compare("ava256", {f"official loader (workers {w})": lambda: canonical(w),
                              "forebay as-is (AVIF in zips)": forebay_run(asis),
                              "forebay primed + tuned": forebay_run(primed)}, batches=60, warm=8)
    _bench.profile("ava256", "forebay as-is", asis)
    _bench.profile("ava256", "forebay primed", primed)
