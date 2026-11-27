"""GPU time of the JPEG planes -> RGB step three ways, per image (batch of B 400x300 4:2:0 images cropped to 160^2,
bilinear): (1) jpeg_ycc_to_rgb launched per image + image_crop_resize, (2) jpeg_ycc_to_rgb_batch (one launch) +
image_crop_resize. (A third way - the crop kernel sampling the planes, converting per sample - measured 6.4 us vs
4.1 batched on an A100 and was dropped: it recomputes the upsampling for every footprint sample.)
One JSON line: YCCBENCH {...}."""
import json
import sys

import numpy as np
import torch
import triton

from forebay.kernels.image import image_crop_resize
from forebay.kernels.jpeg import jpeg_ycc_to_rgb, jpeg_ycc_to_rgb_batch

B = int(sys.argv[1]) if len(sys.argv) > 1 else 256
w, h, BLOCK, ow = 400, 300, 256, 160
cw, ch = (w + 1) // 2, (h + 1) // 2
al = lambda n: (n + 255) // 256 * 256  # noqa: E731
per = al(w * h) + 2 * al(cw * ch)
planes = torch.randint(0, 256, (B * per,), dtype=torch.uint8, device="cuda")
rgb = torch.empty((B * h * w * 3,), dtype=torch.uint8, device="cuda")
out = torch.empty((B, 3, ow, ow), dtype=torch.uint8, device="cuda")


def descs(ycc):
    d = np.zeros((B, 10), np.int32)
    d64, df = d.view(np.int64), d.view(np.float32)
    for i in range(B):
        d64[i, 0] = i * per if ycc else i * h * w * 3
        d[i, 2], d[i, 3] = w, h
        df[i, 4:8] = (40.0, 30.0, 320.0, 240.0)
        d[i, 9] = (1 | (2 << 1) | (2 << 4)) if ycc else 0
    return torch.from_numpy(d).cuda()


dr = descs(False)
P = planes.view(B, per)
t64 = torch.tensor([v for i in range(B) for v in (P[i].data_ptr(), P[i].data_ptr() + al(w * h),
                                                   P[i].data_ptr() + al(w * h) + al(cw * ch),
                                                   rgb.data_ptr() + i * h * w * 3)], dtype=torch.int64, device="cuda")
t32 = torch.tensor([w, h, cw, ch, 2, 2, 0, 0] * B, dtype=torch.int32, device="cuda")


def crop(src, d):
    image_crop_resize[(B, triton.cdiv(ow * ow, BLOCK))](src, d.view(torch.int64), d, d.view(torch.float32), out, ow, ow,
                                                         0, BLOCK=BLOCK)


def per_image():
    for i in range(B):
        p = P[i]
        jpeg_ycc_to_rgb[(triton.cdiv(w * h, BLOCK),)](p, w, p[al(w * h):], p[al(w * h) + al(cw * ch):], cw, cw, ch, 2, 2,
                                                       0, rgb[i * h * w * 3:], w, h, BLOCK=BLOCK)
    crop(rgb, dr)


def batched():
    jpeg_ycc_to_rgb_batch[(B, triton.cdiv(w * h, BLOCK))](t64, t32, BLOCK=BLOCK)
    crop(rgb, dr)


def gpu_us(fn, n=20):
    fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n / B * 1e3


r = dict(gpu=torch.cuda.get_device_name(0), batch=B, per_image_us=gpu_us(per_image), batched_us=gpu_us(batched))
print("YCCBENCH " + json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
