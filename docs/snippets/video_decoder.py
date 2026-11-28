import subprocess

import torch

import forebay as fb

# fb.VideoDecoder is the decoder on its own, outside a pipeline: feed it an Annex-B H.264 stream.
subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", "data/episodes/front/0.mp4", "-c:v", "copy",
                "-an", "-bsf:v", "h264_mp4toannexb", "-f", "h264", "data/front0.h264"], check=True)
stream = open("data/front0.h264", "rb").read()

for output, size in ((fb.VideoOutput.RGB, None), (fb.VideoOutput.RGB, (64, 32)), (fb.VideoOutput.RGB_PLANAR, None),
                     (fb.VideoOutput.NV12, None)):
    dec = fb.VideoDecoder(fb.Codec.H264, output=output, size=size)
    frames = dec.feed(stream) + dec.finish()
    t = torch.from_dlpack(frames[0])      # each frame is consumed once, zero-copy
    print(f"{output.name:10} size={size}: {len(frames)} frames, first {tuple(t.shape)} {t.dtype} on {t.device}")
