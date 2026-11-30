"""Video prime with GOP selection: K400 val (320p, source GOPs) -> choose_gop for a 16-frame
stride-2 clip pipeline -> prime N rows re-encoded at the chosen GOP with rebuilt media indexes.
Checks: the primed keyframes sit on the chosen grid; the planner on the primed dataset decodes what the
sample predicted (decoded / clip, bytes / s); the GPU lane decodes the primed clips, and its frames
match the source video's frames at the same frame numbers (same timing, PSNR).
python bench/spec/check_bake_video.py K400_LANCE SCRATCH MANIFEST_BIN [N] [x264|nvenc]"""
import os
from forebay.tools._manifest import read_rows as _read_rows
import shutil
import sys

import cv2
import numpy as np
import torch
import forebay as fb
import forebay._forebay as fbn
import pyarrow.ipc as ipc

src, scratch, mbin = sys.argv[1:4]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 96
ENC = fb.Encoder(sys.argv[5] if len(sys.argv) > 5 else "x264")
os.makedirs(scratch, exist_ok=True)
os.environ["PATH"] = os.path.dirname(mbin) + os.pathsep + os.environ["PATH"]  # forebay-manifest for choose_gop


def pipe_on(uri, **kw):
    return fb.Pipeline(fb.Plan(fb.Dataset(uri), batch=8, seed=0)).video(frames=16, stride=2, size=224, **kw)


p = pipe_on(src)
out = os.path.join(scratch, "k400-baked")
spec = fb.Video(gop=fb.Gop.AUTO, sample=12, pipeline=p, encoder=ENC, crf=20 if ENC is fb.Encoder.X264 else 23,
                workers=4 if ENC is fb.Encoder.X264 else 3)
rep = fb.prime(src, out, rows=range(N), transcode={"media": spec}, manifest_bin=mbin, tmpdir=scratch, verify=8)
print(rep.text())
assert rep.verify["media"]["ok"], rep.verify
g = rep.gop["media"]
chosen = next(r for r in g.rows if r["gop"] == g.chosen)

# Keyframes on the chosen grid (rebuilt indexes: read the media back and re-probe a few).
rows = _read_rows(os.path.join(out, "_forebay"))
objs = ipc.open_file(os.path.join(out, "_forebay", "objects.arrow")).read_all().column(0).to_pylist()
for r in (0, N // 2, N - 1):
    o, off, ln = (rows.column(f"media.{k}")[r].as_py() for k in ("object", "offset", "len"))
    with open("/" + objs[o] if not objs[o].startswith("/") else objs[o], "rb") as f:
        f.seek(off)
        data = f.read(ln)
    tmp = os.path.join(scratch, "probe.mp4")
    open(tmp, "wb").write(data)
    _, st = fbn.ingest(tmp)
    kt = np.diff(st["keyframe_times"])
    assert np.all(kt <= g.chosen + 1.5 / st["fps"]), (r, kt.max())
print(f"keyframes every <= {g.chosen:g} s (+1 frame) in the primed media")

# The planner on the primed rows vs what the sample predicted.
v = pipe_on(out).plan_view(steps=100, resolve=True, media_sample=1 << 20).samples
ok = v["ok"]
dec = v["decoded"][ok].mean()
srows = _read_rows(os.path.join(src, "_forebay"))
sobjs = ipc.open_file(os.path.join(src, "_forebay", "objects.arrow")).read_all().column(0).to_pylist()
# Bytes: growth over the source on the same rows vs the growth the sample measured (the sample
# spans the whole dataset; absolute rates differ between subsets).
grow = sum(rows.column("media.len").to_pylist()) / sum(srows.column("media.len").to_pylist()[:N])
src_row = next(r for r in g.rows if r["gop"] is None)
pred = chosen["bytes_per_s"] / src_row["bytes_per_s"]
print(f"primed: {dec:.1f} decoded / clip (sample predicted {chosen['decoded']:.1f}); bytes {grow:.2f}x the source's "
      f"(sample predicted {pred:.2f}x)")
assert abs(dec / chosen["decoded"] - 1) < 0.15 and abs(grow / pred - 1) < 0.15

# The GPU lane decodes the primed clips; frames match the source's at the same frame numbers.


def frames_of(rows_t, objs_t, base, r, idx):
    o, off, ln = (rows_t.column(f"media.{k}")[r].as_py() for k in ("object", "offset", "len"))
    name = objs_t[o]
    path = name if name.startswith("/") else "/" + name
    with open(path, "rb") as f:
        f.seek(off)
        data = f.read(ln)
    tmp = os.path.join(scratch, f"f{base}.mp4")
    open(tmp, "wb").write(data)
    cap = cv2.VideoCapture(tmp)
    want, got, k = set(int(i) for i in idx), {}, 0
    while len(got) < len(want):
        okf, fr = cap.read()
        if not okf:
            break
        if k in want:
            got[k] = cv2.resize(fr[..., ::-1], (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32)
        k += 1
    return [got.get(int(i)) for i in idx]


def psnr(a, b):
    return 10 * np.log10(255 ** 2 / max(np.mean((a - b) ** 2), 1e-9))


it = pipe_on(out).to_torch("cuda:0")
_, b = next(iter(it))
assert b["video"].shape == (8, 16, 3, 224, 224), b["video"].shape
keys = sorted(b.keys())
fr_key = "frame" if "frame" in b else None
ps_src, ps_lane = [], []
for j in range(4):
    r = int(b["row"][j])
    fps = rows.column("fps")[r].as_py()
    idx = (b[fr_key][j].cpu().numpy() if fr_key else
           np.round(float(b["start"][j]) * fps).astype(int) + 2 * np.arange(16))
    primed = frames_of(rows, objs, "b", r, idx)
    orig = frames_of(srows, sobjs, "s", r, idx)  # primed row r is source row r (storage order)
    lane = b["video"][j].permute(0, 2, 3, 1).float().cpu().numpy()
    for t in range(16):
        if primed[t] is not None and orig[t] is not None:
            ps_src.append(psnr(primed[t], orig[t]))
            ps_lane.append(psnr(lane[t], primed[t]))
print(f"primed vs source frames at the same numbers: PSNR {np.mean(ps_src):.1f} dB (min {np.min(ps_src):.1f}); "
      f"lane vs cv2 decode of the primed media: {np.mean(ps_lane):.1f} dB")
assert np.min(ps_src) > 30 and np.mean(ps_lane) > 28
shutil.rmtree(out)
print("ok")
