import json
import os

import numpy as np

import forebay
from forebay import writer

os.makedirs("data", exist_ok=True)
vectors = [np.full(4, i, np.float32) for i in range(16)]
notes = [
    json.dumps({"boxes": [[i, i, i + 2, i + 3]] * (1 + i % 3)}).encode()
    for i in range(16)
]
schema = {"x": writer.Tensor(np.float32, (4,)), "note": writer.Blob()}
with writer.Writer("data/notes", schema, overwrite=True) as output:
    output.write({"x": vectors, "note": notes})
plan = forebay.Plan(forebay.Dataset("data/notes"), global_batch_size=4, seed=0)


# a whole batch's payloads at once
def parse(batch: forebay.Batch) -> forebay.Batch:
    batch["boxes"] = [
        np.asarray(json.loads(n)["boxes"], np.float32) for n in batch["note"]
    ]
    return batch


pipe = (
    forebay.Pipeline(plan)
    .tensor("x", forebay.DType.FLOAT32, (4,))
    .raw_bytes("note")
    .map(parse)
)
step, batch = next(iter(pipe.to_numpy()))
print(batch["x"][:, 0].tolist(), [len(b) for b in batch["boxes"]])
