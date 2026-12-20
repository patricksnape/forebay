import numpy as np

import forebay
from forebay import writer

vectors = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
with writer.Writer("data/vectors", {"embedding": writer.Blob()}) as output:
    output.write({"embedding": [row.tobytes() for row in vectors]})

ds = forebay.Dataset("data/vectors")
plan = forebay.Plan(ds, global_batch_size=2, shuffle=forebay.Shuffle.NONE)
pipe = forebay.Pipeline(
    plan,
    # raw bytes record no dtype or shape: give them
    forebay.Tensor("embedding", dtype=forebay.DType.FLOAT32, shape=(3,)),
).to_numpy()
for step, batch in pipe.epoch(0):
    print(batch["embedding"].tolist())
