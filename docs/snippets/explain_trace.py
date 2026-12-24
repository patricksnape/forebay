import json

import forebay

pipe = (
    forebay.Pipeline(
        forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0),
        forebay.Image(),
    )
    .transform(forebay.RandomResizedCrop(224), forebay.HFlip())
    .to_torch("cuda:0")
)

with forebay.trace("data/run.json"):
    for step, batch in pipe.steps():
        if step == 5:
            break

events = json.load(open("data/run.json"))
events = events["traceEvents"] if isinstance(events, dict) else events
names = sorted({e["name"] for e in events if "name" in e})
print(len(events), "events;", ", ".join(names[:8]))
