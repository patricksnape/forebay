# num_workers / prefetch_factor / pin_memory / persistent_workers have no processes behind them: threads, a
# lookahead, a buffer pool. The batches do not depend on any of them.
import torch

import forebay as fb

plan = fb.Plan(fb.Dataset("data/ds"), batch=32, seed=0)
base = fb.Pipeline(plan).image(size=64).augment(fb.ColorJitter(0.4, 0.4, 0.4, 0.1), fb.Normalize((0.5,) * 3, (0.25,) * 3))


def first_steps(pipe, n=3):
    out = []
    for step, batch in pipe:
        out.append((list(batch["row"]), batch["image"].clone()))
        if len(out) == n:
            return out


few = first_steps(base.to_torch("cuda:0", threads=2, lookahead=2))
many = first_steps(base.to_torch("cuda:0", threads=8, lookahead=8, max_batches_out=6, prefetch=1))
print("threads=2 lookahead=2 vs threads=8 lookahead=8:",
      all(a[0] == b[0] and torch.equal(a[1], b[1]) for a, b in zip(few, many)))

# The same knobs as a saved, per-machine profile (fb.tune measures one; the tuning wins over the arguments).
profile = fb.Tuning(threads=4, lookahead=6, staging_buffers=8)
print(profile)
pipe = base.to_torch("cuda:0", tuning=profile)
