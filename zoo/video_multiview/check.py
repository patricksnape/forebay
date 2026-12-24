"""Video test-time multi-view (mmaction2 / VideoMAE K400: 5 clips x 3 crops, clip_len 16,
frame_interval 4): forebay Clips(per_row=5, align=EVEN, views=ThreeViews(224)) vs mmaction's
SampleFrames(test_mode) + ThreeCrop (ported, reference.py). Per view: frame numbers == mmaction's frame indices; crop box == ThreeCrop's
box in source pixels; a batch holds whole videos (views grouped by row); pixels vs decord decode +
cv2 short-side resize + crop (mmaction's own decode / resize path).
python zoo/video_multiview/check.py K400_INDEX (the mp4s indexed in place: forebay.index.files)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _harness import Report  # noqa: E402

import forebay  # noqa: E402
import forebay_loader as L  # noqa: E402
import reference as R  # noqa: E402

uri = sys.argv[1]
r = Report("video_multiview")
V = L.CLIPS * L.CROPS
a = forebay.attributes(forebay.Dataset(uri)).values
it = L.pipeline(uri, videos=2).to_torch("cuda:0").steps()
frames_ok = boxes_ok = grouped = loop_views = views = 0
batches = []
for k in range(10):
    _, b = next(it)
    rows = b["row"]
    fr = b["frame"].cpu().numpy()
    crop = b["crop"].cpu().numpy()
    grouped += all((rows[i * V:(i + 1) * V] == rows[i * V]).all() for i in range(len(rows) // V))
    for i, row in enumerate(rows):
        n, w, h = int(a["frames"][row]), int(a["width"][row]), int(a["height"][row])
        v = i % V
        ref = R.test_clips(n, L.FRAMES, L.STRIDE, L.CLIPS)[v // L.CROPS]
        x0, y0, x1, y1 = R.three_crops(w, h)[v % L.CROPS]
        views += 1
        if (ref[-1] < ref[0]):  # looped past the end (mmaction 'loop'): forebay repeats the last frame
            loop_views += 1
            frames_ok += (fr[i][fr[i] >= 0] == ref[:len(fr[i][fr[i] >= 0])]).all()
        else:
            frames_ok += (fr[i] == ref).all()
        boxes_ok += np.allclose(crop[i], [x0, y0, x1 - x0, y1 - y0], atol=1e-3)
    if k < 2:
        batches.append((rows, b["video"][:: L.CROPS * 2].cpu().numpy(), fr[:: L.CROPS * 2]))
it.close()
r.check("frame numbers == mmaction test clips", frames_ok == views, views=views, equal=int(frames_ok),
        looped=loop_views)
r.check("crop boxes == ThreeCrop (source pixels)", boxes_ok == views, equal=int(boxes_ok))
r.check("each batch holds whole videos (views grouped)", grouped == 10, batches=10)
# Pixels: decord (mmaction DecordDecode) + cv2 bilinear Resize(-1, 224) + crop, for a few views.
import cv2  # noqa: E402
import decord  # noqa: E402
paths = forebay.row_keys(forebay.Dataset(uri))  # (each row's mp4)
diffs = []
for rows, vids, frs in batches:
    for j, row in enumerate(rows[:: L.CROPS * 2]):
        vr = decord.VideoReader(paths[int(row)])
        imgs = vr.get_batch(list(frs[j])).asnumpy()
        h, w = imgs.shape[1:3]
        s = 224 / min(w, h)
        rw, rh = int(w * s + 0.5), int(h * s + 0.5)
        view = (j * L.CROPS * 2) % V
        x0 = [0, 2 * ((rw - 224) // 2), (rw - 224) // 2][view % L.CROPS] if rh == 224 else 0
        y0 = [0, 2 * ((rh - 224) // 2), (rh - 224) // 2][view % L.CROPS] if rw == 224 else 0
        ref = np.stack([cv2.resize(f, (rw, rh), interpolation=cv2.INTER_LINEAR)[y0:y0 + 224, x0:x0 + 224] for f in imgs])
        got = vids[j].transpose(0, 2, 3, 1)
        diffs.append(np.abs(got.astype(np.float32) - ref).mean())
r.check("pixels vs decord + cv2 resize + crop (mean abs, uint8 levels)", max(diffs) < 4.0,
        mean=float(np.mean(diffs)), worst=float(max(diffs)))
# The optimized torch loader's views against mmaction's steps (decode, resize, clip, ThreeCrop).
import torch  # noqa: E402

import reference_optimized as O  # noqa: E402

ds, equal = O.Frames(paths), True
for i in range(0, len(paths), max(1, len(paths) // 12)):
    f, at = ds[i]
    got = O.views(f.cuda(), at.cuda()).permute(0, 1, 3, 4, 2).cpu().numpy()
    vr = decord.VideoReader(paths[i], num_threads=1)
    clips = R.test_clips(len(vr), L.FRAMES, L.STRIDE, L.CLIPS)
    for v in range(V):
        im = vr.get_batch(list(clips[v // L.CROPS])).asnumpy()
        h, w = im.shape[1:3]
        s = 224 / min(w, h)
        rw, rh = int(w * s + 0.5), int(h * s + 0.5)
        off = [0, 2 * ((max(rw, rh) - 224) // 2), (max(rw, rh) - 224) // 2][v % L.CROPS]
        y0, x0 = (0, off) if rh == 224 else (off, 0)
        want = np.stack([cv2.resize(a, (rw, rh), interpolation=cv2.INTER_LINEAR)[y0:y0 + 224, x0:x0 + 224] for a in im])
        equal &= bool((got[v] == want).all())
r.check("optimized torch: every view == mmaction's (decord, cv2 resize, ThreeCrop)", equal)
r.gap("clips running past a short video's end: mmaction loops to the start, forebay repeats the last "
      "frame (frame -1)")
r.gap("forebay crops then resizes (antialiased, GPU); mmaction resizes the whole frame (cv2 bilinear) "
      "then crops: equal up to interpolation")
r.done()
