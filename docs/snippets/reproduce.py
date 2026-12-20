import numpy as np

import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0)


def make() -> forebay.Pipeline:
    ops = (forebay.RandomResizedCrop(64), forebay.HFlip())
    return forebay.Pipeline(plan, forebay.Image()).transform(*ops).to_numpy()


seen = {}  # an uninterrupted run: steps 0 to 2
for step, batch in make():
    seen[step] = batch["image"].copy()
    if step == 2:
        break

stopped = make()  # a run stopped after step 1 and checkpointed
for step, batch in stopped:
    if step == 1:
        break
state = stopped.state_dict()

resumed = make()  # a new process: restore, and take the next step
resumed.load_state_dict(state)
step, batch = next(iter(resumed))

restored_same = np.array_equal(batch["image"], seen[2])
assert restored_same
print("restored step", step, "same pixels:", restored_same)
batch_at_same = np.array_equal(make().batch_at(2)["image"], seen[2])
assert batch_at_same
print("batch_at(2) same pixels:", batch_at_same)
