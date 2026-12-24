import numpy as np

import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0)


def make_pipeline() -> forebay.Pipeline:
    return (
        forebay.Pipeline(plan, forebay.Image())
        .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
        .to_numpy()
    )


pipe = make_pipeline()
for step, batch in pipe.steps():
    if step == 1:
        state = pipe.state_dict()
    if step == 2:
        expected = batch["image"].copy()
        break

resumed = make_pipeline()
resumed.load_state_dict(state)
step, batch = next(resumed.steps())

assert step == 2
np.testing.assert_array_equal(batch["image"], expected)
np.testing.assert_array_equal(pipe.batch_at(2)["image"], expected)
print("Both batches match step 2.")
