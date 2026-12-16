import numpy as np

import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0)
pipe = (
    forebay.Pipeline(plan)
    .image()
    .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
    .to_numpy()
)

# Training logs a loss per step. Here a stand-in: the step whose batch is
# brightest.
log = {}
for step, batch in pipe:
    log[step] = float(batch["image"].mean())
    if step == 11:
        break
spike = max(log, key=log.get)

# 1. The batch, exactly as training saw it: the same rows, crops, flips and
# pixels, made on its own.
again = pipe.batch_at(spike)
print(
    "step",
    spike,
    "loss",
    round(log[spike], 1),
    "rebuilt:",
    round(float(again["image"].mean()), 1),
)

# 2. Its samples: each row's file, and the draws that augmented it.
keys = forebay.row_keys(pipe)
worst = int(
    np.argmax(again["image"].reshape(len(again["row"]), -1).mean(axis=1))
)
row = int(again["row"][worst])
print(
    "brightest sample: row",
    row,
    keys[row].split("/")[-2:],
    "flipped:",
    bool(again["flip"][worst]),
)

# 3. What the plan read for that step: its rows and bytes, from the manifest
# alone.
view = pipe.plan_view(steps=1, start=spike)
rows_match = sorted(view.samples["row"].tolist()) == sorted(
    again["row"].tolist()
)
assert rows_match
print(
    "planned rows match:",
    rows_match,
    "bytes read:",
    int(view.steps["bytes"][0]),
)
