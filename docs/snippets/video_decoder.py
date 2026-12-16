import subprocess

import torch

import forebay

# forebay.VideoDecoder is the decoder on its own, outside a pipeline. Feed it an
# Annex-B H.264 stream.
subprocess.run(
    [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        "data/episodes/front/0.mp4",
        "-c:v",
        "copy",
        "-an",
        "-bsf:v",
        "h264_mp4toannexb",
        "-f",
        "h264",
        "data/front0.h264",
    ],
    check=True,
)
stream = open("data/front0.h264", "rb").read()

for output, size in (
    (forebay.VideoOutput.RGB, None),
    (forebay.VideoOutput.RGB, (64, 32)),
    (forebay.VideoOutput.RGB_PLANAR, None),
    (forebay.VideoOutput.NV12, None),
):
    dec = forebay.VideoDecoder(forebay.Codec.H264, output=output, size=size)
    frames = dec.feed(stream) + dec.finish()
    # zero-copy; each frame can be consumed once
    t = torch.from_dlpack(frames[0])
    print(
        f"{output.name:10} size={size}: {len(frames)} frames, first {tuple(t.shape)} {t.dtype} on {t.device}"
    )
