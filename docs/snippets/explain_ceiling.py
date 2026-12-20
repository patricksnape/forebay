from typing import Any

import forebay

pipe = (
    forebay.Pipeline(
        forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0),
        forebay.Image(),
    )
    .transform(forebay.RandomResizedCrop(224), forebay.HFlip())
    .to_torch("cuda:0")
)


def train_step(batch: forebay.Batch) -> Any:
    return batch["image"].float().mean()


# One real batch is read once, then train_step runs on it again and again: no
# IO, no decode.
ceiling = pipe.ceiling(train_step)
print(ceiling)
print(
    f"{ceiling['step_ms']:.2f} ms per step = {ceiling['samples_per_s']:.0f} samples/s at most"
)

for step, batch in pipe:
    train_step(batch)
    if step == 30:
        break

# Once measured, the ceiling shows in explain() and in the pipeline's view.
print(
    [
        line
        for line in pipe.explain(print_report=False).summary
        if line.startswith("ceiling")
    ]
)
view = pipe.view(steps=8)
print(
    round(view.ceiling["step_ms"], 2),
    "ms per step in the view; estimate() trains at that step time by default",
)
