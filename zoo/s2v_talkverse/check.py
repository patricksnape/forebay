"""Speech-to-video training input (TalkVerse, snap-research/TalkVerse): forebay vs TalkVerse's own dataset class.

For each clip forebay delivers, TalkVerse's `__getitem__` is run on the same video with its random start forced to
forebay's first frame (and its reference-frame draw forced to the window's first frame); then, per clip:

- the 145 frames: same bucket shape, pixels within resize rounding (TalkVerse: PIL bilinear on the decoded frame, then
  centre crop; forebay: the crop box resized on the GPU);
- the audio: TalkVerse's 92,160-sample window (torchaudio resample of the whole track, sliced at start / 25 s) vs
  forebay's clip audio (cut at the clip's first frame and resampled on the CPU), sample for sample below 6 kHz.
  The decoded samples are identical; the resamplers differ only near Nyquist: torchaudio's default kernel (Hann,
  6 zero crossings, cutoff 0.99 of 8 kHz: its roll-off starts near 6 kHz) vs forebay's (Hann, 16 zero crossings,
  cutoff at 8 kHz). The error is reported per band;
- the text embedding: forebay's `context[:context_len]` == TalkVerse's `.pt`, bit for bit;
- the reference frame (TalkVerse's `input_image`, forced to the window's first frame) == forebay's frame 0, within
  resize rounding;
- the clip starts: within TalkVerse's range (0 .. frames - 185); videos too short for a clip never drawn.

With PRIMED_DIR, forebay reads a primed dataset of the same videos (`prime_for`, made there if absent) and its
rows are mapped back to the source's (`forebay.source_rows`); the re-encode adds its own rounding to the pixels.

python zoo/s2v_talkverse/check.py DATASET_DIR TALKVERSE_REPO [PRIMED_DIR]
"""
import os
import sys

import numpy as np
import torch

import forebay

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from _harness import Report  # noqa: E402

import forebay_loader as L  # noqa: E402
import reference as R  # noqa: E402

root, repo = sys.argv[1:3]
primed_dir = sys.argv[3] if len(sys.argv) > 3 else None
if os.environ.get("CHECK_LOG"):
    forebay.log.set_level(forebay.log.Level.DEBUG)
r = Report("s2v_talkverse")
ref = R.dataset(root, repo)
g = type(ref).__getitem__.__globals__  # (the module's globals: its `random`)
real_random = g["random"]


def lowpass(x: np.ndarray, hz: float = 7000.0, rate: int = 16000) -> np.ndarray:
    f = np.fft.rfft(x.astype(np.float64))
    f[np.fft.rfftfreq(len(x), 1 / rate) > hz] = 0
    return np.fft.irfft(f, len(x))


class Forced:
    """TalkVerse's `random` with the clip start and the reference draw forced."""

    def __init__(self, start: int):
        self.start = start

    def randint(self, a, b):
        assert a <= self.start <= b, (a, self.start, b)  # (forebay's start lies in TalkVerse's range)
        return self.start

    def choice(self, seq):
        return seq[0]


# (one decoder session: a 145-frame 720p clip is ~400 MB of VRAM, and the check runs on small GPUs too)
pipe = L.pipeline(os.path.join(root, "forebay"), repo, batch=1, seed=0, decode=forebay.VideoDecode.NVDEC,
                  tuning=forebay.Tuning(video=forebay.tuning.Video(sessions=1)))
frames = {int(x["_row"]): int(x["frames"]) for x in pipe.plan.dataset.sql("SELECT _row, frames FROM labels")}
if primed_dir is not None:
    from forebay.priming import prime_for, primed_pipeline

    if os.path.exists(os.path.join(primed_dir, "_forebay")):
        pipe = primed_pipeline(pipe, primed_dir)
    else:
        rep = prime_for(pipe, primed_dir)
        print("prime:", "; ".join(rep.notes))
        pipe = rep.pipeline
to_source = forebay.source_rows(pipe)  # (identity on the source dataset)
eligible = {k for k, n in frames.items() if n >= L.FRAMES + L.MARGIN}
it = pipe.to_torch("cuda:0").steps()
BANDS = (2000, 4000, 6000, 7000)
band_err = {hz: [] for hz in BANDS}
pix_mean, pix_p99, ref_img, full_err, lens, rows = [], [], [], [], [], []
shapes_ok = ctx_ok = starts_ok = 0
N = 24
for _, (_, b) in zip(range(N), it):
    row, f0 = int(to_source[int(b["row"][0])]), int(L.frame_starts(b)[0])
    rows.append(row)
    starts_ok += 0 <= f0 <= frames[row] - L.FRAMES - L.MARGIN
    g["random"] = Forced(f0)
    try:
        d = ref[row]
    finally:
        g["random"] = real_random
    tv = d["video"]  # [145, 3, h, w] float in [0, 1]
    fv = b["video"][0].cpu().float() / 255
    shapes_ok += tuple(tv.shape) == tuple(fv.shape)
    if tuple(tv.shape) == tuple(fv.shape):
        diff = (tv - fv).abs() * 255
        pix_mean.append(float(diff.mean()))
        pix_p99.append(float(diff.flatten()[::97].quantile(0.99)))
        ref_img.append(float(((d["input_image"].reshape(fv[0].shape) - fv[0]).abs() * 255).mean()))
        if pix_mean[-1] > 4:
            print(f"  row {row}: forebay max {float(fv.max()):.3f}, TalkVerse max {float(tv.max()):.3f}, failures "
                  f"{b['failures']}, replaced {b['replaced']}, short {b['short']}")
            per = diff.mean(dim=(1, 2, 3))
            print(f"  row {row} start {f0}: mean {pix_mean[-1]:.1f} levels; worst frames "
                  f"{per.topk(3).indices.tolist()} ({per.topk(3).values.round().tolist()}), first {per[:3].tolist()}")
    ta = d["audio"].numpy()
    fa = b["audio"][0, 0].float().cpu().numpy()
    lens.append((len(ta), len(fa)))
    n = min(len(ta), len(fa))
    full_err.append(float(np.abs(fa[:n] - ta[:n]).mean() / (np.abs(ta[:n]).mean() + 1e-9)))
    inner = slice(320, n - 320)  # (20 ms from each edge: forebay's cut has no samples before the window)
    for hz in BANDS:
        lo_f, lo_t = lowpass(fa[:n], hz), lowpass(ta[:n], hz)
        band_err[hz].append(float(np.abs(lo_f[inner] - lo_t[inner]).mean() / (np.abs(lo_t[inner]).mean() + 1e-9)))
    k = int(b["context_len"][0])
    ctx_ok += bool(torch.equal(b["context"][0, :k].cpu(), d["context"]))
it.close()

r.check("clips start in TalkVerse's range (0 .. frames - 185)", starts_ok == N, clips=N, in_range=starts_ok)
r.check("only eligible videos drawn (>= 185 frames)", set(rows) <= eligible, drawn=len(set(rows)),
        eligible=len(eligible), videos=len(frames))
r.check("frames: TalkVerse's bucket shape", shapes_ok == N, clips=N, same_shape=shapes_ok)
r.check("frames: pixels within resize rounding", bool(pix_mean) and max(pix_mean) < 4.0,
        mean_levels=round(float(np.mean(pix_mean)), 3), worst_clip_mean=round(max(pix_mean), 3),
        p99_levels=round(float(np.median(pix_p99)), 2))
r.check("reference frame == frame 0 of the clip (TalkVerse's draw forced to it)",
        len(ref_img) == N and max(ref_img) < 4.0, worst_mean_levels=round(max(ref_img), 3))
r.check("audio: TalkVerse's window, sample for sample below 6 kHz",
        all(a == b for a, b in lens) and max(band_err[6000]) < 0.01, samples=lens[0][0],
        **{f"below_{hz // 1000}k_median_max": (round(float(np.median(e)), 5), round(max(e), 5))
           for hz, e in band_err.items()}, full_band_median=round(float(np.median(full_err)), 4))
r.check("text embedding == TalkVerse's .pt, bit for bit", ctx_ok == N, clips=N, equal=ctx_ok)
# The optimized torch loader against TalkVerse's dataset, with the same draws.
import random  # noqa: E402

import reference_optimized as O  # noqa: E402

ds, pix, same, aud = O.Clips(ref), [], True, 0.0
for i in sorted(eligible)[:8]:
    random.seed(i)
    want = ref[i]
    random.seed(i)
    got = O.finish(ref, *ds[i])
    same &= got["video"][0].shape == want["video"].shape and torch.equal(got["context"][0].cpu(), want["context"])
    pix.append(float((got["video"][0].cpu() - want["video"]).abs().mean() * 255))
    pix.append(float((got["input_image"][0].cpu() - want["input_image"]).abs().mean() * 255))
    aud = max(aud, float((got["audio"][0].cpu() - want["audio"]).abs().max()))
r.check("optimized torch: clips and reference frames == TalkVerse's (mean levels), embeddings equal",
        bool(same) and max(pix) < 4.0, worst=max(pix), clips=len(pix) // 2)
r.check("optimized torch: audio == TalkVerse's", aud < 1e-5, max_abs=aud)
r.done()
