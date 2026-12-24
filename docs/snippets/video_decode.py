import itertools

import torch

import forebay

ds = forebay.Dataset("data/videos", kind=forebay.SourceKind.FOLDER)
plan = forebay.Plan(
    ds,
    global_batch_size=4,
    seed=0,
    units=forebay.Clips(frames=8, align=forebay.Align.KEYFRAME),
)


def batches(decode: forebay.VideoDecode) -> list[torch.Tensor]:
    """Copies of the first 4 batches of clips, decoded with `decode`."""
    pipe = (
        forebay.Pipeline(plan, forebay.Video(decode=decode))
        .transform(forebay.Resize((64, 64)))
        .to_torch("cuda:0")
    )
    return [b["video"].clone() for _, b in itertools.islice(pipe.steps(), 4)]


ref = batches(forebay.VideoDecode.NVDEC)
for decode in (forebay.VideoDecode.CPU, forebay.VideoDecode.HYBRID):
    same = all(torch.equal(a, b) for a, b in zip(ref, batches(decode)))
    assert same
    print(f"{decode.name:7} byte-identical to NVDEC: {same}")
