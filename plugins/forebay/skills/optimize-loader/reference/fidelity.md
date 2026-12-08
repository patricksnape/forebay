# Checking a faster pipeline is still correct

Each tier of the trade-off ladder in [SKILL.md](../SKILL.md#2-the-trade-off-ladder) changes the data in a known
way, and each has a check that proves the change stayed within it. Run the tier's check against the baseline
pipeline before reporting a speed-up from that tier. The checks below run without training.

## Tier 0: identical batches

Runtime knobs (`forebay.Tuning`), core counts and pinning cannot change a batch, so one spot check suffices:

```python
def rows(pipe, steps=20):
    it = iter(pipe)
    out = [list(next(it)[1]["row"]) for _ in range(steps)]
    it.close()
    return out

assert rows(baseline) == rows(candidate)   # the same rows, step by step
```

## Tier 1: same samples, pixels correct but not bit-exact

Decoder placement (`jpeg=`, `resize_on=`, `dct_scaling=`, the sizing transforms' `interpolation=`) changes pixels slightly, and priming
re-encodes and resizes them. Compare the **evaluation path** (no random ops) image by image, matched by source row:

```python
import numpy as np

import forebay

def eval_images(pipe, source_rows=None, batches=8):
    """{source row: float image} from a deterministic pipeline: shuffle off, centre crop, no random ops."""
    out, it = {}, iter(pipe)
    for _ in range(batches):
        _, b = next(it)
        img = b["image"].float().cpu().numpy() if hasattr(b["image"], "cpu") else np.asarray(b["image"], np.float32)
        for i, r in enumerate(b["row"]):          # (b["row"] is an int64 NumPy array)
            out[int(source_rows[r]) if source_rows is not None else int(r)] = img[i]
    it.close()
    return out

def levels(a, b):
    """Mean and worst-image absolute difference, and the worst PSNR, in the images' own units (0-255 for uint8)."""
    keys = sorted(a.keys() & b.keys())
    d = np.array([np.abs(a[k] - b[k]).mean() for k in keys])
    mse = np.array([((a[k] - b[k]) ** 2).mean() for k in keys])
    return {"images": len(keys), "mean": float(d.mean()), "worst": float(d.max()),
            "min_psnr_db": float(10 * np.log10(255 ** 2 / max(mse.max(), 1e-12)))}

# A primed pipeline with shuffle off reads primed rows 0..N, which map to scattered source rows: build the
# baseline over exactly those source rows (Plan(rows=...)), so the two sets overlap.
src = forebay.source_rows(primed)                       # primed row -> source row
cand = eval_images(primed_eval, src)                    # primed_eval: the eval pipeline on the primed dataset
base = eval_images(make_eval(rows=sorted(cand)))        # make_eval(rows=): the baseline eval pipeline over those rows
print(levels(base, cand))
```

Read the numbers against the baseline's own decoder spread: compare the baseline's default decode path with its
CPU path (`dct_scaling=False, resize_on=forebay.ResizeOn.CPU`) the same way. That gap, about 1 level and above 40 dB,
is the scale of "correct but not bit-exact". A decoder choice should land within it. A prime adds a re-encode
and a second resize (area to the primed size, then the pipeline's own): about 2 levels and 37 dB for JPEG
quality 95 on ImageNet, with single images near 28 dB. Look at any image below 25 dB, or a mean above about 3
levels: a shifted crop, a wrong channel order or a missing normalisation is a bug, not a trade-off. Labels must
match exactly per source row.

## Tier 2: same dataset and distribution, different sample sequence

Priming's read order, `forebay.Runs`, `forebay.Blocks`, window plans and keyframe-aligned clips change **which
samples share a batch and in what order**, to read fewer, larger ranges. Three properties must hold, and the plan
view checks all three without reading data:

```python
import numpy as np

def mix(pipe, steps=200, label="label"):
    s = pipe.plan_view(steps=steps, columns=(label,)).samples
    lab, st, row = np.asarray(s[label]), np.asarray(s["step"]), np.asarray(s["row"])
    k = lab.max() + 1
    share = [np.bincount(lab[st == j], minlength=k).max() / (st == j).sum() for j in range(steps)]
    return {"max_class_share_per_batch": float(np.mean(share)), "distinct_rows": len(set(row.tolist())),
            "uses": len(row)}

print(mix(baseline), mix(candidate))
```

1. **Coverage.** Over an epoch, every row is used as often as before (once, or as its weights say): compare
   `distinct_rows` and `uses` over one epoch's steps (`pipe.steps_per_epoch(0)`).
2. **Batch mix.** The largest class's share per batch stays close to the baseline's. It rises when neighbouring
   rows share a label, which is the case for a dataset stored in class or video order: a toy set stored by class
   went from 0.36 (global shuffle) to 0.50 with `Runs(8)`. On such data use a primed copy (stored in a shuffled
   read order), a smaller run or block, or a window plan that mixes blocks, and re-check.
3. **What `tradeoffs()` reports.** `pipe.tradeoffs()` lists each candidate plan's requests, bytes, estimated rate
   and the diversity it gives up; quote it next to the measured gain.

For video, aligning clips to keyframes (`align=forebay.Align.KEYFRAME`) changes where clips start: compare the
distribution of clip start times against the baseline's (a KS test), and say how far the starts moved (at most one
GOP; prime with a short GOP to make it small).

## Tier 3: changes the distribution

Lower training resolution, fewer or weaker augmentations, dropping slow samples, subsampling the data. These change
what the model learns, so they are not loader optimizations: never apply one without the user's explicit decision,
and then report it as a change to the training recipe.
