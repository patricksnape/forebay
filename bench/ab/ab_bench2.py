"""GPU-path A/B, part 2: patch and audio lanes (see ab_bench.py)."""
import json, os, sys, time
sys.path.insert(0, os.path.expanduser("~/git/forebay/zoo/medical_monai"))
import torch
import forebay

D = os.path.expanduser("~/.cache/claude-scratch/datasets")


def rate(make, warm, n):
    it = make().steps()
    for _ in range(warm):
        next(it)
    torch.cuda.synchronize()
    t, s = time.perf_counter(), 0
    for _ in range(n):
        _, b = next(it)
        x = b.get("image", b.get("audio"))
        s += x.shape[0]
    torch.cuda.synchronize()
    r = s / (time.perf_counter() - t)
    it.close()
    return r


def patches():
    from forebay_loader import pipeline
    return pipeline(f"{D}/medical/spleen-f16", batch=4).to_torch("cuda:0")


def audio():
    return (forebay.Pipeline(forebay.Plan(forebay.Dataset(f"{D}/librispeech/lance-train-clean-100"), global_batch_size=64, seed=0,
                                          units=forebay.Spans(seconds=10.0)), forebay.Audio(rate=16000)).to_torch("cuda:0"))


def audio_budget():
    edges = [float(e) for e in range(2, 32, 2)]
    return (forebay.Pipeline(forebay.Plan(forebay.Dataset(f"{D}/librispeech/lance-train-clean-100"), global_batch_size=256, seed=0,
                                          units=forebay.Spans(max_seconds=30.0),
                                          batching=forebay.Budget(seconds=200.0, buckets=edges), last=forebay.Last.PARTIAL),
                             forebay.Audio(rate=16000)).to_torch("cuda:0"))


out = {}
for name, make, warm, n in [("patches", patches, 10, 60), ("audio", audio, 10, 80), ("audio_budget", audio_budget, 10, 80)]:
    try:
        out[name] = rate(make, warm, n)
    except Exception as e:
        out[name] = f"error: {type(e).__name__}: {e}"[:200]
    print(name, out[name], flush=True)
json.dump(out, open(sys.argv[1], "w"))
