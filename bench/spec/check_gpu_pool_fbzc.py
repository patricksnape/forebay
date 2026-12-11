"""GPU decoded pool with FBZC images decompressed on the GPU (nvCOMP): fills are copied from the
decompression region after the batch's decompression; batches are identical whatever the pool size
and equal to CPU decompression; the pool hits. python bench/spec/check_gpu_pool_fbzc.py SINTEL_FBZC"""
import sys

import torch
import forebay as fb

uri = sys.argv[1]
N = 24


def run(pool_mb, decompress):
    p = (fb.Pipeline(fb.Plan(fb.Dataset(uri), global_batch_size=8, seed=2,
                             window=fb.StorageWindow(reuse=4, pool_mb=64, block_mb=16),
                             weights=W))
         .image(column="img1", format=fb.ImageFormat.FBZC, decompress=decompress).transform(fb.RandomResizedCrop((218, 512)), fb.HFlip(), columns=["img1"])
         .to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=6),
                                                image=fb.tuning.Image(gpu_pool_mb=pool_mb))))
    it, out = iter(p), []
    for i, (_, b) in enumerate(it):
        out.append((b["row"].tolist(), b["img1"].clone()))
        if i == N - 1:
            break
    it.close()
    c = {}
    for lane in p._state["stats"]["lanes"]:
        c.update(lane.counters())
    return out, c


rows = fb.Pipeline(fb.Plan(fb.Dataset(uri), global_batch_size=8)).image(column="img1", format=fb.ImageFormat.FBZC).transform(fb.RandomResizedCrop(224), fb.HFlip(), columns=["img1"]).plan_view(steps=1).epoch_samples
W = (4.0,) * int(rows)
big, cb = run(1024, fb.Decompress.GPU)
small, cs = run(1, fb.Decompress.GPU)
cpu, _ = run(1024, fb.Decompress.CPU)
for (ra, a), (rb, b), (rc, c) in zip(big, small, cpu):
    assert ra == rb == rc, "rows differ"
    assert torch.equal(a, b), "GPU-decompressed FBZC: pixels depend on the pool"
    assert torch.equal(a, c), "GPU decompression differs from CPU"
print(f"FBZC on the GPU: pool 1024 MB {cb.get('pool_hits')} hits / {cb.get('pool_fills')} fills, pool 1 MB "
      f"{cs.get('pool_hits')} hits; {N} batches identical, == CPU decompression")
assert cb["pool_hits"] > 0
print("ok")
