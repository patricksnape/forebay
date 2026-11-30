"""Per-video GOPs: K400 val 320p, N videos, a 16-frame stride-2 clip pipeline whose plan reads every
4th video 8x as often (weights 4 vs 0.5). Primes with gop=fb.Gop.PER_VIDEO and with the best single GOP
under the same byte budget; the planner on each primed dataset (exact decoded counts, the same weights)
measures NVDEC time per epoch and the bytes. Checks: per-video decodes less within the budget, hot
videos get shorter GOPs, predictions hold, each video's keyframes follow its own GOP, verify ok.
python bench/spec/check_bake_pergop.py K400_LANCE SCRATCH MANIFEST_BIN [N] [nvenc|x264] [SECOND_LANCE]
With SECOND_LANCE (e.g. OpenVid: other resolutions / rates / lengths): the union of both, N / 2 videos
of each, uniform weights; per-dataset mean GOPs instead of the hot / cold check."""
import os
from forebay.tools._manifest import read_rows as _read_rows
import shutil
import sys

import numpy as np
import forebay as fb
import forebay._forebay as fbn
import pyarrow.ipc as ipc
from forebay.plan_view import NVDEC_FPS_720P, PICTURE_PX

src, scratch, mbin = sys.argv[1:4]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 120
ENC = fb.Encoder(sys.argv[5] if len(sys.argv) > 5 else "nvenc")
second = sys.argv[6] if len(sys.argv) > 6 else None
os.makedirs(scratch, exist_ok=True)
n_of = lambda u: _read_rows(os.path.join(u, "_forebay")).num_rows  # noqa: E731
if second:
    from forebay.tools.union import union

    n1 = n_of(src)
    union(os.path.join(scratch, "union"), [src, second], names=["k400", "second"])
    src = os.path.join(scratch, "union")
    SEL = list(range(N // 2)) + list(range(n1, n1 + N // 2))
else:
    SEL = list(range(N))
total = n_of(src)
hot = (lambda r: False) if second else (lambda r: r % 4 == 0)  # noqa: E731
sel = set(SEL)
W = tuple(((4.0 if hot(r) else 0.5) if not second else 1.0) if r in sel else 0.0 for r in range(total))
WB = tuple(W[r] for r in SEL)  # the primed rows, in storage order


def pipe_on(uri, w):
    return fb.Pipeline(fb.Plan(fb.Dataset(uri), batch=8, seed=0, weights=w)).video(frames=16, stride=2, size=224)


p = pipe_on(src, W)
spec = dict(encoder=ENC, crf=20 if ENC is fb.Encoder.X264 else 23, workers=4 if ENC is fb.Encoder.X264 else 3, pipeline=p)
out_pv = os.path.join(scratch, "pergop")
rep = fb.prime(src, out_pv, rows=SEL, transcode={"media": fb.Video(gop=fb.Gop.PER_VIDEO, **spec)},
              manifest_bin=mbin, tmpdir=scratch, verify=6)
print(rep.text())
g = rep.gop["media"]
assert rep.verify["media"]["ok"]
g_uni = g.predicted["uniform"][0]
out_un = os.path.join(scratch, "unigop")
rep_u = fb.prime(src, out_un, rows=SEL, transcode={"media": fb.Video(gop=g_uni, **spec)}, manifest_bin=mbin,
                tmpdir=scratch)
print(f"uniform prime at {g_uni:g} s: {rep_u.out_bytes / 1e6:.1f} MB written")
unit = (1280 * 720 + PICTURE_PX) * NVDEC_FPS_720P


def measure(uri, epochs=6):
    rows = _read_rows(os.path.join(uri, "_forebay"))
    pp = pipe_on(uri, WB)
    a, b = pp.epoch_bounds(0)
    s = pp.plan_view(steps=(b - a) * epochs, start=a, resolve=True, media_sample=1 << 30).samples
    ok = s["ok"]
    cost = s["decoded"][ok] * (s["width"][ok].astype(float) * s["height"][ok] + PICTURE_PX) / unit * 1e3
    return cost.sum() / epochs, sum(rows.column("media.len").to_pylist()), rows


c_pv, b_pv, rows_pv = measure(out_pv)
c_un, b_un, _ = measure(out_un)
pred_b, pred_c = g.predicted["per_video"]
_, ub, uc = g.predicted["uniform"]
print(f"per-video: {b_pv / 1e6:.1f} MB, {c_pv / 1e3:.2f} s NVDEC / epoch (predicted {pred_b / 1e6:.1f} MB, "
      f"{pred_c / 1e3:.2f} s)")
print(f"uniform {g_uni:g} s: {b_un / 1e6:.1f} MB, {c_un / 1e3:.2f} s (predicted {ub / 1e6:.1f} MB, {uc / 1e3:.2f} s)")
print(f"per-video decodes {100 * (1 - c_pv / c_un):.0f}% less at {b_pv / b_un:.2f}x the uniform prime's bytes")
cap = g.budget * sum(v[0] + v[1] / max(fb.Video().candidates) for v in g.curves.values())
same_b, same_c = g.predicted["per_video_same_bytes"]
print(f"predicted at the uniform prime's bytes: per-video {same_c / 1e3:.2f} s vs {uc / 1e3:.2f} s")
assert c_pv < c_un and b_pv <= 1.02 * cap, "per-video should decode less within the budget"
assert same_b <= ub * 1.0001 and same_c <= uc, "per-video at the same bytes should not decode more"
assert abs(b_pv / pred_b - 1) < 0.1 and abs(c_pv / pred_c - 1) < 0.15, "per-video predictions"
if second:
    a_ = [g.gops[r] for r in SEL[:N // 2]]
    b_ = [g.gops[r] for r in SEL[N // 2:]]
    print(f"mean GOP: k400 {np.mean(a_):.2f} s ({sorted(set(a_))}), second {np.mean(b_):.2f} s ({sorted(set(b_))})")
else:
    gh = np.mean([g.gops[r] for r in SEL if hot(r)])
    gc = np.mean([g.gops[r] for r in SEL if not hot(r)])
    print(f"mean GOP: hot videos {gh:.2f} s, the rest {gc:.2f} s")
    assert gh < gc
objs = ipc.open_file(os.path.join(out_pv, "_forebay", "objects.arrow")).read_all().column(0).to_pylist()
seen = {}
for k, r in enumerate(SEL):
    seen.setdefault(g.gops[r], k)  # primed row k is source row SEL[k]
for gg, r in sorted(seen.items()):
    o, off, ln = (rows_pv.column(f"media.{k}")[r].as_py() for k in ("object", "offset", "len"))
    with open("/" + objs[o].lstrip("/"), "rb") as f:
        f.seek(off)
        data = f.read(ln)
    tmp = os.path.join(scratch, "probe.mp4")
    open(tmp, "wb").write(data)
    _, st = fbn.ingest(tmp)
    gaps = np.diff(st["keyframe_times"])
    assert len(gaps) == 0 or (gaps.max() <= gg + 1.5 / st["fps"] and np.median(gaps) >= gg - 1.5 / st["fps"]), (gg, gaps)
print(f"keyframes follow each video's GOP ({sorted(seen)} s checked)")
for d in (out_pv, out_un) + ((os.path.join(scratch, "union"),) if second else ()):
    shutil.rmtree(d)
print("ok")
