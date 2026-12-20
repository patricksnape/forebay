import os

import numpy as np

import forebay
from forebay import writer


def ply(points: np.ndarray) -> bytes:
    """A binary little-endian PLY file of float32 (x, y, z) points."""
    head = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\nend_header\n"
    )
    return head.encode() + np.asarray(points, "<f4").tobytes()


os.makedirs("data", exist_ok=True)
rng = np.random.default_rng(0)
clouds = [rng.normal(size=(n, 3)) for n in (5, 0, 3, 8, 2, 6, 1, 4)]
schema = {"cloud": writer.Blob(), "label": np.int64}
with writer.Writer("data/clouds", schema, overwrite=True) as output:
    output.write({"cloud": [ply(c) for c in clouds], "label": list(range(8))})

plan = forebay.Plan(forebay.Dataset("data/clouds"), global_batch_size=4, seed=0)
decoder = forebay.Decoder("pointcloud")
print([(o.name, o.dtype.value, o.ragged, o.shape) for o in decoder.outputs()])
pipe = forebay.Pipeline(
    plan, forebay.Tensor("cloud", decoder=decoder), forebay.Fields("label")
).to_numpy()
step, batch = next(iter(pipe))
offsets = batch[forebay.keys.offsets_of("points")]
print(batch["points"].shape, offsets.tolist(), batch["label"].tolist())
first = batch["points"][offsets[0] : offsets[1]]  # the first sample's points
assert len(first) == len(clouds[batch["label"][0]])
