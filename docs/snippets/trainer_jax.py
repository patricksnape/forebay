import argparse
import glob
import os
import pickle

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from jax.experimental import multihost_utils
from jax.sharding import NamedSharding, PartitionSpec

import forebay

parser = argparse.ArgumentParser()
parser.add_argument("--processes", type=int, default=1)
parser.add_argument("--process-id", type=int, default=0)
parser.add_argument("--cpu", action="store_true")
args = parser.parse_args()
if args.cpu:
    jax.config.update("jax_platforms", "cpu")
# (one process per host; each one runs this script with its id)
if args.processes > 1:
    jax.distributed.initialize(
        "localhost:12355", args.processes, args.process_id
    )

files = sorted(os.path.abspath(f) for f in glob.glob("data/images/*/*.jpg"))
if jax.process_index() == 0 and not os.path.exists("data/jx_train/_forebay"):
    forebay.index.files(
        "data/jx_train", files, fields_from_path=forebay.index.PARENT
    )
# (the others wait for process 0's index)
multihost_utils.sync_global_devices("indexed")
STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

# One global batch over every process's devices: forebay reads each process's
# share of it (the plan's rank is the process), and
# make_array_from_process_local_data puts the shares together into one
# jax.Array.
# (data parallel)
mesh = jax.make_mesh(
    (jax.device_count(),), ("data",), axis_types=(jax.sharding.AxisType.Auto,)
)
batch_sharding = NamedSharding(mesh, PartitionSpec("data"))
device = None if args.cpu else jax.local_devices()[0].id


def pipeline() -> forebay.Pipeline:
    plan = forebay.Plan(
        forebay.Dataset("data/jx_train"),
        global_batch_size=32,
        seed=0,
        world_size=jax.process_count(),
        rank=jax.process_index(),
    )
    pipe = forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    pipe = pipe.transform(
        forebay.RandomResizedCrop(64),
        forebay.HFlip(),
        forebay.Normalize(*STATS),
    )
    return pipe.to_jax(device) if device is not None else pipe.to_numpy()


class CNN(nnx.Module):
    def __init__(self, rngs: nnx.Rngs) -> None:
        self.c1 = nnx.Conv(3, 16, (3, 3), rngs=rngs)
        self.c2 = nnx.Conv(16, 32, (3, 3), rngs=rngs)
        self.out = nnx.Linear(32, 4, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        x = nnx.max_pool(nnx.relu(self.c1(x)), (2, 2), (2, 2))
        return self.out(nnx.relu(self.c2(x)).mean((1, 2)))


@nnx.jit
def train_step(
    model: CNN, opt: nnx.Optimizer, x: jax.Array, y: jax.Array
) -> jax.Array:
    def loss(m: CNN) -> jax.Array:
        return optax.softmax_cross_entropy_with_integer_labels(m(x), y).mean()

    value, grads = nnx.value_and_grad(loss)(model)
    opt.update(model, grads)
    return value


def train(resume: str | None = None, steps: int = 20) -> list[np.ndarray]:
    """Train `steps` batches (two per optimizer step), from a checkpoint when
    given; returns every batch's rows."""
    model = CNN(nnx.Rngs(0))
    opt = nnx.Optimizer(
        model,
        optax.MultiSteps(optax.adamw(3e-3), every_k_schedule=2),
        wrt=nnx.Param,
    )
    pipe, done = pipeline(), 0
    if resume:
        with open(resume, "rb") as f:
            saved = pickle.load(f)
        nnx.update(model, saved["model"])
        nnx.update(opt, saved["opt"])
        # (the loop continues from the saved step)
        pipe.load_state_dict(saved["pipe"])
        done = saved["batches"]
    rows = []
    for _, b in pipe:  # (endless: epochs follow one another)
        rows.append(np.asarray(b["row"]))
        # (NHWC for nnx.Conv)
        image = jnp.transpose(jnp.asarray(b["image"]), (0, 2, 3, 1))
        x = jax.make_array_from_process_local_data(batch_sharding, image)
        y = jax.make_array_from_process_local_data(
            batch_sharding, jnp.asarray(b["label"])
        )
        train_step(model, opt, x, y)
        done += 1
        if done == 10 and jax.process_index() == 0:
            # The model and optimizer state as host arrays, and the pipeline's
            # position, after batch 10.
            state = {
                "model": jax.device_get(nnx.state(model)),
                "opt": jax.device_get(nnx.state(opt)),
                "pipe": pipe.state_dict(),
                "batches": done,
            }
            with open("ckpt-jax-batch10.pkl", "wb") as f:
                pickle.dump(state, f)
        if done == steps:
            return rows
    return rows


first = train()
multihost_utils.sync_global_devices("saved")
resumed = train(resume="ckpt-jax-batch10.pkl")
same = all(
    np.array_equal(a, b) for a, b in zip(first[10:], resumed, strict=True)
)
assert same
print(
    f"process {jax.process_index()}: {len(first)} batches of {len(first[0])}; resumed after batch 10, "
    f"same rows: {same}"
)
# (every process's rows)
everyone = multihost_utils.process_allgather(np.stack(first))
if jax.process_index() == 0:
    steps = np.moveaxis(
        np.asarray(everyone).reshape(jax.process_count(), len(first), -1), 0, 1
    )
    disjoint = all(len(np.unique(s)) == s.size for s in steps)
    assert disjoint
    print(
        f"world size {jax.process_count()}: no row is in two ranks' shares of a step: {disjoint}"
    )
