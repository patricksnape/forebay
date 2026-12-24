# --8<-- [start:log]
import numpy as np

import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0)
pipe = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
    .to_numpy()
)

# Use brightness as a stand-in for the loss in a training log.
log = {}
for step, batch in pipe.steps():
    log[step] = float(batch["image"].mean())
    if step == 11:
        break
spike = max(log, key=log.get)
# --8<-- [end:log]

# --8<-- [start:replay]
again = pipe.batch_at(spike)
print(
    "step",
    spike,
    "brightness",
    round(log[spike], 1),
    "rebuilt:",
    round(float(again["image"].mean()), 1),
)
# --8<-- [end:replay]

# --8<-- [start:file]
keys = forebay.row_keys(pipe)
brightest = int(
    np.argmax(again["image"].reshape(len(again["row"]), -1).mean(axis=1))
)
row = int(again["row"][brightest])
print(
    "brightest sample: row",
    row,
    keys[row].split("/")[-2:],
    "flipped:",
    bool(again["flip"][brightest]),
)
# --8<-- [end:file]

# --8<-- [start:verify]
view = pipe.view(steps=1, start=spike)
rows_match = sorted(view.samples["row"].tolist()) == sorted(
    again["row"].tolist()
)
assert rows_match
print(
    "planned rows match:",
    rows_match,
    "planned bytes:",
    int(view.steps["bytes"][0]),
)
# --8<-- [end:verify]
