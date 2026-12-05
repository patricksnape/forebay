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

Decoder placement (`jpeg=`, `resize=`, `dct_scaling=`, `interpolation=`) and the re-encode of priming change pixels
slightly. Compare the **evaluation path** (no random ops) image by image, matched by source row, against the
baseline:

```python
import numpy as np

def eval_images(pipe_fn, source_rows=None, batches=8):
    """{source row: image} from a deterministic pipeline: shuffle off, centre crop, no random ops."""
    pipe = pipe_fn()
    out, it = {}, iter(pipe)
    for _ in range(batches):
        _, b = next(it)
        for i, r in enumerate(b["row"]):
            key = int(source_rows[r]) if source_rows is not None else int(r)
            out[key] = np.asarray(b["image"][i].float().cpu() if hasattr(b["image"], "cpu") else b["image"][i],
                                  np.float32)
    it.close()
    return out

base = eval_images(make_eval_baseline)
cand = eval_images(make_eval_candidate, forebay.source_rows(primed))   # source_rows only for a primed dataset
common = base.keys() & cand.keys()
d = np.array([np.abs(base[k] - cand[k]).mean() for k in common])          # in the images' own units
```

Convert to 0-255 levels (multiply by the `Normalize` std times 255 if the batch is normalised) and report the
mean, the worst image, and the PSNR. Good results: mean about 1 level or less, PSNR above 40 dB for decoder
choices; above 35-40 dB for a lossy prime at training resolution (`prime_for`'s `report.text()` prints its own
PSNR on verification samples). Labels must match exactly per source row.

If the change is large or the PSNR low, look at the worst image: a shifted crop, a wrong channel order or a
missing normalisation is a bug, not a trade-off.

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
