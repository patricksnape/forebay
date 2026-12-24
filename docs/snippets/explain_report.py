from typing import Any

import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0)
pipe = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(
        forebay.RandomResizedCrop(224),
        forebay.HFlip(),
        forebay.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    )
    .to_torch("cuda:0")
)

# check() reports problems in the spec and the plan before a byte is read.
print(pipe.check())


# Train for a while. This train_step is a cheap stand-in for a real one.
def train_step(batch: forebay.Batch) -> Any:
    return batch["image"].mean()


for step, batch in pipe.steps():
    train_step(batch)
    if step == 30:
        break

stats = pipe.stats()
print(
    {
        k: (round(v, 2) if isinstance(v, float) else v)
        for k, v in stats.items()
        if k != "io"
    }
)

report = pipe.explain()
print(report)
print(report.loader_bound, len(report.findings))
print(sorted(report.as_dict()))
