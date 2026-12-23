"""ASR duration-budget batching: Lhotse DynamicBucketingSampler vs forebay Budget on LibriSpeech
train-clean-100 (28,539 utterances), with Lhotse's own duration bins in both. Per epoch: every
batch within the padded budget (clips x longest <= max_duration), each utterance once, batch count,
batch size distribution, padding overhead, batches per bucket; with and without quadratic_duration;
the engine delivers exactly the planned batches; ranks get their own batches.
python zoo/asr_lhotse/check.py LIBRISPEECH_LANCE [CORPUS] (the folder with LibriSpeech/: also the torch loaders' audio)"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from _harness import Report, frequencies, tv  # noqa: E402

import forebay  # noqa: E402
import forebay_loader as L  # noqa: E402
import reference as R  # noqa: E402

uri = sys.argv[1]
r = Report("asr_lhotse")
d = np.asarray(forebay.attributes(forebay.Dataset(uri))["duration"])
n = len(d)
edges = R.edges(d, 10)
MAXD = 200.0


def fb_epoch(pipe):
    """Epoch-0 batches of the plan (rows per step), and their epochs."""
    v = pipe.plan.view(steps=int(d.sum() / MAXD * 3))
    sm = v.samples
    out = []
    for s in np.unique(sm["step"]):
        m = sm["step"] == s
        if (sm["epoch"][m] == 0).all():
            out.append(sm["row"][m].tolist())
    return out


def stats(batches, quadratic=None):
    eff = (lambda x: x + x * x / quadratic) if quadratic else (lambda x: x)
    padded = np.asarray([len(b) * max(eff(d[i]) for i in b) for b in batches])
    sizes = np.asarray([len(b) for b in batches])
    real = sum(d[i] for b in batches for i in b)
    pad_over = sum(len(b) * max(d[i] for i in b) for b in batches) / real - 1
    bucket = np.searchsorted(edges, [d[b[0]] for b in batches], side="right")
    return padded, sizes, pad_over, bucket


def ks(a, b):
    a, b = np.sort(a), np.sort(b)
    g = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, g, "right") / len(a) - np.searchsorted(b, g, "right") / len(b)).max())


for q in (None, 30.0):
    tag = f"quadratic {q}" if q else "linear"
    lb = R.epoch(d, MAXD, 10, quadratic=q)
    fpipe = L.pipeline(uri, edges, MAXD, quadratic=q)
    fbb = fb_epoch(fpipe)
    # (the bounds a trainer's pipe.epoch(0) uses: the epoch's batches, all of them)
    r.check(f"[{tag}] steps_per_epoch(0) == the epoch's batches", fpipe.plan.steps(0) == len(fbb),
            steps_per_epoch=fpipe.plan.steps(0), batches=len(fbb))
    for name, bs in (("lhotse", lb), ("forebay", fbb)):
        used = np.bincount(np.concatenate([np.asarray(b) for b in bs]), minlength=n)
        r.check(f"[{tag}] {name}: each utterance once per epoch", bool((used == 1).all()), batches=len(bs))
    lp, ls, lo, lbk = stats(lb, q)
    fp, fs, fo, fbk = stats(fbb, q)
    # Lhotse adds a cut, then stops when one more of the longest would exceed: a batch whose last cut
    # raised the longest can overshoot. forebay checks before adding: never over the budget.
    r.check(f"[{tag}] forebay padded size <= max_duration (Lhotse may overshoot)", bool((fp <= MAXD + 1e-6).all()),
            forebay_max=float(fp.max()), lhotse_max=float(lp.max()),
            lhotse_over=float((lp > MAXD + 1e-6).mean()))
    r.check(f"[{tag}] batches per epoch", abs(len(lb) - len(fbb)) / len(lb) < 0.03, lhotse=len(lb), forebay=len(fbb))
    r.check(f"[{tag}] batch size distribution (KS)", ks(ls, fs) < 0.06, ks=ks(ls, fs), lhotse_mean=float(ls.mean()),
            forebay_mean=float(fs.mean()))
    r.check(f"[{tag}] padding overhead (padded / real - 1)", abs(lo - fo) < 0.02, lhotse=float(lo), forebay=float(fo))
    t = tv(frequencies(lbk, 11), frequencies(fbk, 11))
    r.check(f"[{tag}] batches per bucket (TV)", t < 0.05, tv=t)

# Delivered == planned; two ranks: each its own batch.
pipe = L.pipeline(uri, edges, MAXD)
v = pipe.plan.view(steps=6).samples
it = iter(pipe.to_torch("cuda:0"))
ok = True
for k, (_, b) in enumerate(it):
    ok &= b["row"].tolist() == v["row"][v["step"] == k].tolist()
    ok &= tuple(b["audio"].shape)[0] == int((v["step"] == k).sum())
    if k == 5:
        break
it.close()
r.check("engine batches == plan.view() (variable sizes)", bool(ok))
r0 = fb_epoch(L.pipeline(uri, edges, MAXD, world_size=2, rank=0))
r1 = fb_epoch(L.pipeline(uri, edges, MAXD, world_size=2, rank=1))
both = np.concatenate([np.concatenate([np.asarray(b) for b in r0]), np.concatenate([np.asarray(b) for b in r1])])
r.check("2 ranks: disjoint batches covering the epoch once", len(both) == n and len(np.unique(both)) == n,
        rank0=len(r0), rank1=len(r1))

# The optimized torch loader's audio against Lhotse's collate_audio, on batches of files of mixed lengths.
if len(sys.argv) > 2:
    import glob

    from lhotse import CutSet, Recording
    from lhotse.dataset.collation import collate_audio

    import reference_optimized as O

    flacs = sorted(glob.glob(os.path.join(sys.argv[2], "LibriSpeech", "train-clean-100", "*", "*", "*.flac")))
    worst, same = 0.0, True
    for files in np.random.default_rng(0).choice(flacs, (12, 14), replace=False):
        cuts = CutSet.from_cuts(Recording.from_file(f).to_cut() for f in files)
        want, want_len = collate_audio(cuts)
        got, got_len = O.Waves()[cuts]
        same &= got_len.tolist() == want_len.tolist() and got.shape == want.shape
        worst = max(worst, float((got.float() / 32768 - want).abs().max()))
    r.check("optimized torch: audio and lengths == Lhotse's collate_audio", same and worst < 1e-6, max_abs=worst, clips=168)
r.gap("Lhotse's stopping rule lets a batch overshoot max_duration when its last cut is the longest (up to "
      "~1.1-1.6x here); forebay's budget is a hard ceiling (same size distribution)")
r.gap("Lhotse picks a random ready bucket from a 20k-cut buffer; forebay emits a bucket's batch when it fills "
      "in the global shuffled stream (both deterministic per seed; equal statistics, not equal batches)")
r.done()
