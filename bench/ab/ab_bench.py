"""GPU-path A/B: steady-state samples/s of forebay pipelines with whichever forebay is installed.
    python ab_bench.py OUT.json   (run alternately in the old- and new-wheel envs; data warm in page cache)"""
import json, os, sys, time
sys.path.insert(0, os.path.expanduser("~/git/forebay/zoo/image_cls_timm"))
import torch
import forebay

D = os.path.expanduser("~/.cache/claude-scratch/datasets")
IN500 = f"{D}/in500/val/lance"
K400 = f"{D}/k400/val320g05"


def rate(make, warm=20, n=120):
    pipe = make()
    it = pipe.steps()
    for _ in range(warm):
        next(it)
    torch.cuda.synchronize()
    t, s = time.perf_counter(), 0
    for _ in range(n):
        _, b = next(it)
        s += next(v for v in b.values() if hasattr(v, "shape") and v.ndim >= 4).shape[0]
    torch.cuda.synchronize()
    r = s / (time.perf_counter() - t)
    it.close()
    return r


def timm():
    from forebay_loader import pipeline
    return pipeline(IN500, batch=256).to_torch("cuda:0")


def image():
    return forebay.Pipeline(forebay.Plan(forebay.Dataset(IN500), global_batch_size=256, seed=0), forebay.Image()).transform(forebay.RandomResizedCrop(224), forebay.HFlip()).to_torch("cuda:0")


def video():
    return (forebay.Pipeline(forebay.Plan(forebay.Dataset(K400), global_batch_size=8, seed=0, units=forebay.Clips(frames=16)),
                             forebay.Video()).transform(forebay.Resize((224, 224)))
            .to_torch("cuda:0"))


out = {}
for name, make in [("image", image), ("timm_full", timm), ("video", video)]:
    try:
        out[name] = rate(make, n=60 if name == "video" else 120)
    except Exception as e:
        out[name] = f"error: {type(e).__name__}: {e}"[:200]
    print(name, out[name], flush=True)
json.dump(out, open(sys.argv[1], "w"))
