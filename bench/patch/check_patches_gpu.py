"""patches(decompress=fb.Decompress.GPU) == patches(decompress=fb.Decompress.CPU), bit for bit: nvCOMP decompression of the
volume chunks + the gather kernel against the CPU workers' decode + assemble, on 96^3 patches
(150 batches), 160^3 patches larger than the volumes (pad value -1000) and an odd 40 x 200 x 72
shape (both padded in every batch). python bench/patch/check_patches_gpu.py VOLUME_LANCE"""
import sys

import torch
import forebay as fb

uri = sys.argv[1]


def pipe(dec, size, pad, seed):
    boxes = fb.Boxes(size=size, center=fb.Foreground("label", fraction=0.5))
    return fb.Pipeline(fb.Plan(fb.Dataset(uri), global_batch_size=2, seed=seed, units=boxes),
                       fb.Tensor("image", role=fb.Role.IMAGE, pad_value=pad, decompress=dec), fb.Tensor("label", role=fb.Role.MASK, belongs_to="image")).to_torch("cuda:0")


for size, pad, n, seed in (((96, 96, 96), 0.0, 150, 11), ((160, 160, 160), -1000.0, 40, 5), ((40, 200, 72), 0.0, 40, 5)):
    # Both pipelines in lockstep, compared batch by batch (nothing kept).
    ia, ib = pipe(fb.Decompress.CPU, size, pad, seed).steps(), pipe(fb.Decompress.GPU, size, pad, seed).steps()
    padded = 0
    for i, ((_, x), (_, y)) in enumerate(zip(ia, ib)):
        assert list(x["row"]) == list(y["row"]), "rows differ"
        assert torch.equal(x["image"], y["image"]) and torch.equal(x["label"], y["label"]), f"{size}: GPU != CPU"
        padded += int((x["image"] == pad).any())
        if i == n - 1:
            break
    ia.close()
    ib.close()
    print(f"{size}, pad {pad}: GPU == CPU on {n} batches ({padded} with pad voxels)")
print("ok")
