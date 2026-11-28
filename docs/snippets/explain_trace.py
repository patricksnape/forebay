import json

import forebay as fb

pipe = fb.Pipeline(fb.Plan(fb.Dataset("data/ds"), batch=64, seed=0)).image(size=224).to_torch("cuda:0")

with fb.trace("data/run.json"):
    for step, batch in pipe:
        if step == 5:
            break

events = json.load(open("data/run.json"))
events = events["traceEvents"] if isinstance(events, dict) else events
names = sorted({e["name"] for e in events if "name" in e})
print(len(events), "events;", ", ".join(names[:8]))
