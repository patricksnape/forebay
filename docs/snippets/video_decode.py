import itertools

import torch

import forebay as fb

ds = fb.Dataset("data/videos", kind=fb.SourceKind.FOLDER)
plan = fb.Plan(ds, batch=4, seed=0)


def batches(decode):
    pipe = fb.Pipeline(plan).video(frames=8, size=64, decode=decode, align=fb.Align.KEYFRAME).to_torch("cuda:0")
    return [b["video"].clone() for _, b in itertools.islice(pipe, 4)]


ref = batches(fb.VideoDecode.NVDEC)
for decode in (fb.VideoDecode.CPU, fb.VideoDecode.HYBRID):
    same = all(torch.equal(a, b) for a, b in zip(ref, batches(decode)))
    print(f"{decode.name:7} byte-identical to NVDEC: {same}")
