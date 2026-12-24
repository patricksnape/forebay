"""SPDL video_classification sampling in forebay: first 0.5 s of each video, 16 frames picked as
torch.linspace(0, n - 1, 16).long() over the window's decoded frames (last repeated when n < 16),
112 x 112. forebay frame numbers must equal SPDL's picks (SPDL NVDEC decode of the same files);
pixel differences are reported (resize filters differ).
python bench/spdl/check_spread.py K400_LANCE_URI [videos]"""
import sys

import numpy as np
import spdl.io
import torch
import forebay as fb

uri = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 32
T, SEC, H = 16, 0.5, 112
ds = fb.Dataset(uri)
_, paths = fb.annotations.row_keys(ds)
cfg = spdl.io.cuda_config(device_index=0, allocator=(torch.cuda.caching_allocator_alloc,
                                                     torch.cuda.caching_allocator_delete))


def spdl_clip(path):
    """SPDL example: demux (0, 0.5), NVDEC, scale 112x112 rgb, linspace / pad to 16 frames."""
    buf = spdl.io.decode_packets_nvdec(spdl.io.demux_video(path, timestamp=(0.0, SEC)), device_config=cfg,
                                       scale_width=H, scale_height=H, pix_fmt="rgb")
    t = spdl.io.to_torch(buf)[:, :3]  # [n, 3, H, W]
    n = len(t)
    idx = torch.linspace(0, n - 1, T).long() if n >= T else torch.cat([torch.arange(n), torch.full((T - n,), n - 1)])
    return t[idx], idx.tolist(), n


sys.path.insert(0, __import__("os").path.dirname(__file__))
from video_classification_forebay import first_seconds  # noqa: E402

plan = fb.Plan(ds, global_batch_size=8, shuffle=fb.Shuffle.NONE, rows=list(range(N)),
               units=fb.Clips(frames=T, spread=SEC, within=first_seconds(ds, SEC)))
pipe = fb.Pipeline(plan, fb.Video()).transform(fb.Resize((H, H))).to_torch("cuda:0")
same = 0
diffs = []
for k, (_, b) in enumerate(pipe.steps()):
    for j, r in enumerate(b["row"]):
        ref, idx, n = spdl_clip(paths[r])
        got = b["frame"][j].tolist()
        assert got == idx, f"row {r} ({paths[r]}): forebay frames {got} != SPDL {idx} (n={n})"
        same += 1
        diffs.append((b["video"][j].float() - ref.float()).abs().mean().item())
    if (k + 1) * 8 >= N:
        break
print(f"{same} videos: forebay frames == SPDL linspace picks; mean |pixel diff| {np.mean(diffs):.2f} "
      f"(max {np.max(diffs):.2f}) on 0-255")
