import argparse
import glob
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator

import forebay

parser = argparse.ArgumentParser()
parser.add_argument("--cpu", action="store_true")
parser.add_argument(
    "--resume", help="a state saved by an earlier run, to continue from"
)
# (ranks come from the launcher: accelerate launch --num_processes N ...)
args = parser.parse_args()

accelerator = Accelerator(cpu=args.cpu, gradient_accumulation_steps=2)
files = sorted(glob.glob("data/images/*/*.jpg"))
with (
    accelerator.main_process_first()
):  # (indexed once, by the main process, before the others read it)
    if not os.path.exists("data/ac_train/_forebay"):
        forebay.index.files(
            "data/ac_train", files, fields_from_path=forebay.index.PARENT
        )
STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
STEPS = 10


def train(resume: str | None) -> list[np.ndarray]:
    """Train to optimizer step STEPS (from a saved state's step, when given);
    returns the rows of every batch."""
    torch.manual_seed(0)
    net = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Linear(32, 4),
    )  # fmt: skip
    # The model and optimizer go through prepare(); the pipeline does not
    # (prepare wraps torch DataLoaders, and forebay already gives each process
    # its share of every global batch, on its device).
    model, opt = accelerator.prepare(
        net, torch.optim.AdamW(net.parameters(), lr=3e-3)
    )
    plan = forebay.Plan(
        forebay.Dataset("data/ac_train"),
        global_batch_size=32,
        seed=0,
        world_size=accelerator.num_processes,
        rank=accelerator.process_index,
    )
    pipe = (
        forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
        .transform(
            forebay.RandomResizedCrop(64),
            forebay.HFlip(),
            forebay.Normalize(*STATS),
        )
        .to_torch(str(accelerator.device))
    )
    # save_state() / load_state() keep the pipeline's position with the weights
    # (it has state_dict and load_state_dict).
    accelerator.register_for_checkpointing(pipe)
    step = 0
    if resume:
        accelerator.load_state(resume)
        step = 5
    rows: list[np.ndarray] = []
    for _, batch in pipe.steps():  # (endless: epochs follow one another)
        rows.append(np.asarray(batch["row"]))
        with accelerator.accumulate(model):
            accelerator.backward(
                F.cross_entropy(model(batch["image"]), batch["label"])
            )
            opt.step()
            opt.zero_grad()
        if accelerator.sync_gradients:  # (an optimizer step was taken)
            step += 1
            if step == 5:
                accelerator.save_state("ckpt-accelerate/step5")
            if step == STEPS:
                break
    return rows


rows = train(args.resume)
rank = accelerator.process_index
if not args.resume:
    np.save(f"ckpt-accelerate/rows-{rank}.npy", np.stack(rows))
    print(
        f"rank {rank}: {len(rows)} batches of {len(rows[0])}, state saved at optimizer step 5 (batch 10)"
    )
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        # (every process's rows: one array of ranks x batches x rows)
        everyone = np.stack(
            [
                np.load(f"ckpt-accelerate/rows-{r}.npy")
                for r in range(accelerator.num_processes)
            ]
        )
        steps = everyone.swapaxes(0, 1)
        disjoint = all(len(np.unique(s)) == s.size for s in steps)
        assert disjoint
        print(
            f"world size {accelerator.num_processes}: no row is in two ranks' shares of a step: "
            f"{disjoint}"
        )
else:
    first = np.load(f"ckpt-accelerate/rows-{rank}.npy")
    same = all(
        np.array_equal(a, b) for a, b in zip(first[10:], rows, strict=True)
    )
    assert same
    print(
        f"rank {rank}: resumed at batch 10, the same rows as the first run: {same}"
    )
accelerator.end_training()
