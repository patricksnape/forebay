# --8<-- [start:packed]
import numpy as np

import forebay
from forebay import writer

# Three molecules: 2, 3 and 1 atoms of 4 features each, and 1, 2 and 0 bonds between atom indices.
atoms = [np.full((n, 4), i, np.float32) for i, n in enumerate((2, 3, 1))]
bonds = [[[0, 1]], [[0, 1], [1, 2]], np.zeros((0, 2))]
schema = {
    "atoms": writer.Tensor(forebay.DType.FLOAT32, (None, 4)),
    "bonds": writer.Tensor(forebay.DType.INT64, (None, 2)),
}
rows = {"atoms": atoms, "bonds": [np.asarray(b, np.int64) for b in bonds]}
writer.write("data/molecules", schema, [rows])

ds = forebay.Dataset("data/molecules")
plan = forebay.Plan(ds, global_batch_size=3, shuffle=forebay.Shuffle.NONE)
pipe = forebay.Pipeline(plan, forebay.Tensor("atoms"), forebay.Tensor("bonds"))
for step, batch in pipe.to_numpy().epoch(0):
    for column in ("atoms", "bonds"):
        offsets = batch[forebay.keys.offsets_of(column)]
        print(column, batch[column].shape, offsets.tolist())
# --8<-- [end:packed]

# --8<-- [start:padded]
padded = forebay.Pipeline(plan, forebay.Tensor("atoms", pad=3)).to_numpy()
_, batch = next(padded.steps())
print(batch["atoms"].shape, batch["atoms_len"].tolist())
assert np.all(batch["atoms"][2, 1:] == 0)
# --8<-- [end:padded]
