import argparse
import glob
import os

import lightning as L
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import forebay

parser = argparse.ArgumentParser()
parser.add_argument("--devices", type=int, default=1)
parser.add_argument(
    "--cpu",
    action="store_true",
    help="run on CPU processes (with --devices 2: two ranks)",
)
args = parser.parse_args()

files = sorted(os.path.abspath(f) for f in glob.glob("data/images/*/*.jpg"))
if not os.path.exists(
    "data/fa_train/_forebay"
):  # (once: fabric.launch() runs this script again per rank)
    forebay.index.files(
        "data/fa_train", files, fields_from_path=forebay.index.PARENT
    )
STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
ACCUMULATE, STEPS = 2, 10

fabric = L.Fabric(
    accelerator="cpu" if args.cpu else "auto", devices=args.devices
)
fabric.launch()


def pipeline() -> forebay.Pipeline:
    # The plan's rank is Fabric's: forebay gives each rank its share of every
    # global batch, so the loop takes the pipeline as it is (no
    # fabric.setup_dataloaders, which is for torch DataLoaders).
    plan = forebay.Plan(
        forebay.Dataset("data/fa_train"),
        global_batch_size=32,
        seed=0,
        world_size=fabric.world_size,
        rank=fabric.global_rank,
    )
    return (
        forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
        .transform(
            forebay.RandomResizedCrop(64),
            forebay.HFlip(),
            forebay.Normalize(*STATS),
        )
        .to_torch(str(fabric.device))
    )


def train(resume: str | None = None) -> list[np.ndarray]:
    """Train STEPS optimizer steps (from a checkpoint's step, when given);
    returns the rows of every batch."""
    torch.manual_seed(0)
    net = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Linear(32, 4),
    )  # fmt: skip
    model, opt = fabric.setup(net, torch.optim.AdamW(net.parameters(), lr=3e-3))
    pipe = pipeline()
    state = {"model": model, "optimizer": opt, "step": 0}
    if resume:
        # The pipeline's position comes back among the entries `state` does not
        # name (a Pipeline is a frozen dataclass, which fabric.save would try to
        # rebuild, so the checkpoint holds its state_dict()).
        rest = fabric.load(resume, state)
        # (the loop continues from the saved step)
        pipe.load_state_dict(rest["pipe"])
    rows: list[np.ndarray] = []
    batches = iter(pipe)  # (endless: epochs follow one another)
    while state["step"] < STEPS:
        for k in range(ACCUMULATE):
            _, batch = next(batches)
            rows.append(np.asarray(batch["row"]))
            with fabric.no_backward_sync(model, enabled=k < ACCUMULATE - 1):
                loss = (
                    F.cross_entropy(model(batch["image"]), batch["label"])
                    / ACCUMULATE
                )
                fabric.backward(loss)
        opt.step()
        opt.zero_grad()
        state["step"] += 1
        if state["step"] == 5:
            fabric.save(
                "ckpt-fabric/step5.ckpt", {**state, "pipe": pipe.state_dict()}
            )
    return rows


first = train()
resumed = train(resume="ckpt-fabric/step5.ckpt")
same = all(
    np.array_equal(a, b) for a, b in zip(first[10:], resumed, strict=True)
)
assert same
print(
    f"rank {fabric.global_rank}: {len(first)} batches of {len(first[0])}; resumed at batch 10, same rows: {same}"
)
mine = np.concatenate(first)
# (every rank's rows, stacked)
everyone = fabric.all_gather(torch.as_tensor(mine))
if fabric.global_rank == 0:
    steps = (
        everyone.reshape(fabric.world_size, len(first), -1)
        .permute(1, 0, 2)
        .reshape(len(first), -1)
    )
    disjoint = all(len(s.unique()) == len(s) for s in steps)
    assert disjoint
    print(
        f"world size {fabric.world_size}: no row is in two ranks' shares of a step: {disjoint}"
    )
