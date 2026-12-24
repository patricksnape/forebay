# Training frameworks: the tested examples

Extracted from "Training frameworks" (https://forebay.readthedocs.io/en/latest/guides/trainers/) by `build_references.py`, with each example script written out in full (in forebay's repository: `docs/snippets/trainer_*.py`, run by the docs' tests and `python/tests/test_trainers.py`). The online page is the current version. Each image script trains on the docs' toy images and checks two things: no row is in two ranks' shares of a step, and a resumed run trains on the rows of the uninterrupted one. Each causal language model script checks the weights it trains against a plain loop with an explicit cross-entropy of the same targets. Use `help(...)` on the installed package for exact signatures.

## What every framework needs

Suppose you train on two GPUs with 32 images per step. Set `global_batch_size=32`
on both processes. Each receives 16 images. If the trainer splits the data again,
you can lose samples. [Multi-GPU](https://forebay.readthedocs.io/en/latest/guides/multi-gpu/#see-which-images-each-rank-gets)
shows how to verify the split on a CPU.

| Framework | How to pass batches | Where to save the position |
|---|---|---|
| [PyTorch Lightning](https://forebay.readthedocs.io/en/latest/guides/trainers/#pytorch-lightning) | Return `forebay.Epochs` from a DataModule | Lightning checkpoint |
| [Lightning Fabric](https://forebay.readthedocs.io/en/latest/guides/trainers/#lightning-fabric) | Iterate over the pipeline | `fabric.save` |
| [Hugging Face Accelerate](https://forebay.readthedocs.io/en/latest/guides/trainers/#hugging-face-accelerate) | Iterate over the pipeline | `accelerator.save_state` |
| [Transformers](https://forebay.readthedocs.io/en/latest/guides/trainers/#transformers-trainer) | Return `forebay.Epochs` from the trainer's loader methods | Callback beside each checkpoint |
| [Keras 3](https://forebay.readthedocs.io/en/latest/guides/trainers/#keras-3) | Pass a generator to `fit` | Callback at the end of each epoch |
| [JAX and Flax](https://forebay.readthedocs.io/en/latest/guides/trainers/#jax-and-flax) | Combine the batches into a sharded array | Alongside the model and optimiser state |

### Connect a PyTorch trainer

1. Pass the framework's `world_size` and `rank` to `forebay.Plan`.
2. Pass its device to `.to_torch()`. Let Forebay divide each batch once.
3. If the trainer expects a loader with a length, wrap the pipeline in
   `forebay.Epochs`. For a loop you control, `pipe.epoch(e)`
   gives you one pass through epoch `e`.
4. Save the pipeline state after an optimiser step. If you accumulate gradients,
   saving between steps can advance the data past batches whose gradients
   you have yet to apply.

| Framework | Rank and world size | Device | How to avoid splitting twice |
|---|---|---|---|
| Lightning | `trainer.global_rank`, `trainer.world_size` | `trainer.strategy.root_device` | Set `use_distributed_sampler=False`. |
| Fabric | `fabric.global_rank`, `fabric.world_size` | `fabric.device` | Skip `fabric.setup_dataloaders`. |
| Accelerate | `accelerator.process_index`, `accelerator.num_processes` | `accelerator.device` | Leave the pipeline out of `accelerator.prepare`. |
| Transformers | `args.process_index`, `args.world_size` | `args.device` | Override `get_train_dataloader`. |

For validation, set `shuffle=forebay.Shuffle.NONE`. The last batch is then a short one, and every sample counts once.
Use `forebay.Epochs(val_pipe, advance=False)` to repeat the same validation
pass after each training epoch.

### Run the image examples

Create `data/images` with [Read your first batch](https://forebay.readthedocs.io/en/latest/getting-started/first-pipeline/).
Choose your framework below, expand the script and save it under the name
shown. Run it from the directory that contains `data/`. The examples create
indexes and checkpoints there, so use a fresh directory for a new experiment.

Each example uses a global training batch of 32. Check the row numbers after
a restart. The reported losses and accuracies can vary with the device.

## PyTorch Lightning

Build the pipelines in the DataModule's `setup` method, where Lightning knows
its rank and device. Wrap each pipeline in `forebay.Epochs`. Lightning saves
the loader's `state_dict()` and calls `load_state_dict()` on restart. It expects
`len(loader)` to give the length of the whole epoch, the default for `Epochs`.

Run `python trainer_lightning.py` on one GPU. Add `--devices 4` for four GPUs
or `--devices 2 --cpu` to check the split using two CPU processes.

<details markdown="1">
<summary>Show trainer_lightning.py</summary>

```python
import argparse
import glob
import os
from typing import Any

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

# The toy images, every 8th held out. Indexed once: Lightning's DDP starts the
# other ranks by running this script again.
files = sorted(glob.glob("data/images/*/*.jpg"))
if not os.path.exists("data/lt_train/_forebay"):
    forebay.index.files(
        "data/lt_train",
        [f for i, f in enumerate(files) if i % 8],
        fields_from_path=forebay.index.PARENT,
    )
    forebay.index.files(
        "data/lt_val",
        [f for i, f in enumerate(files) if i % 8 == 0],
        fields_from_path=forebay.index.PARENT,
    )
STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


class Images(L.LightningDataModule):
    def setup(self, stage: str) -> None:
        # The plan's rank is Lightning's: forebay gives each rank its share of
        # every global batch.
        world_size, rank = self.trainer.world_size, self.trainer.global_rank
        device = str(self.trainer.strategy.root_device)
        train = forebay.Plan(
            forebay.Dataset("data/lt_train"),
            global_batch_size=32,
            seed=0,
            world_size=world_size,
            rank=rank,
        )
        # forebay.Epochs: one epoch per pass, batch dicts, and the epoch and
        # position as checkpoint state (Lightning saves state_dict() and calls
        # load_state_dict() on resume).
        self.train = forebay.Epochs(
            forebay.Pipeline(train, forebay.Image(), forebay.Fields("label"))
            .transform(
                forebay.RandomResizedCrop(64),
                forebay.HFlip(),
                forebay.Normalize(*STATS),
            )
            .to_torch(device)
        )
        val = forebay.Plan(
            forebay.Dataset("data/lt_val"),
            global_batch_size=16,
            seed=0,
            world_size=world_size,
            rank=rank,
            shuffle=forebay.Shuffle.NONE,
            last=forebay.Last.PARTIAL,
        )
        self.val = forebay.Epochs(
            forebay.Pipeline(val, forebay.Image(), forebay.Fields("label"))
            .transform(
                forebay.Resize(73),
                forebay.CenterCrop(64),
                forebay.Normalize(*STATS),
            )
            .to_torch(device, max_failures=0),
            advance=False,  # (an evaluation set passes over epoch 0 every time)
        )

    def train_dataloader(self) -> forebay.Epochs:
        return self.train

    def val_dataloader(self) -> forebay.Epochs:
        return self.val


class Classifier(L.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Linear(32, 4),
        )  # fmt: skip
        self.rows: list[
            np.ndarray
        ] = []  # (the dataset rows each training batch held, to check below)

    def training_step(self, batch: dict[str, Any], i: int) -> torch.Tensor:
        self.rows.append(np.asarray(batch["row"]))
        return F.cross_entropy(self.net(batch["image"]), batch["label"])

    def validation_step(self, batch: dict[str, Any], i: int) -> None:
        hits = (self.net(batch["image"]).argmax(1) == batch["label"]).float()
        self.log("val_acc", hits.mean(), batch_size=len(hits), sync_dist=True)

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.parameters(), lr=3e-3)


def fit(steps: int, resume: str | None = None) -> tuple[L.Trainer, Classifier]:
    torch.manual_seed(0)
    model = Classifier()
    trainer = L.Trainer(
        accelerator="cpu" if args.cpu else "auto",
        devices=args.devices,
        max_steps=steps,
        # (max_steps counts optimizer steps: two batches each)
        accumulate_grad_batches=2,
        # forebay shards by the plan's rank; Lightning must not as well
        use_distributed_sampler=False,
        callbacks=[
            L.pytorch.callbacks.ModelCheckpoint(
                "ckpt", every_n_train_steps=5, save_top_k=-1
            )
        ],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model, datamodule=Images(), ckpt_path=resume)
    return trainer, model


trainer, model = fit(10)
rank = trainer.global_rank
np.save(f"ckpt/rows-{rank}.npy", np.stack(model.rows))
acc = float(trainer.callback_metrics["val_acc"])
print(
    f"rank {rank}: {len(model.rows)} batches of {len(model.rows[0])}, val acc {acc:.2f}"
)
# Resume after the fifth optimiser step, nine batches into this run.
# Compare the remaining rows with the uninterrupted run.
step5 = max(glob.glob("ckpt/*step=5*.ckpt"), key=os.path.getmtime)
again, resumed = fit(10, resume=step5)
# (Optimizer steps of two batches, and one more at each epoch's odd last batch:
# compare the batches after the checkpoint.)
done = len(model.rows) - len(resumed.rows)
same = all(
    np.array_equal(a, b)
    for a, b in zip(model.rows[done:], resumed.rows, strict=True)
)
assert same
print(
    f"rank {rank}: resumed after batch {done}, the same rows as the first run: {same}"
)
trainer.strategy.barrier()
if rank == 0:
    every = [np.load(f"ckpt/rows-{r}.npy") for r in range(trainer.world_size)]
    disjoint = all(
        len(np.unique(np.concatenate(step))) == sum(map(len, step))
        for step in zip(*every)
    )
    assert disjoint
    print(
        f"world size {len(every)}: no row is in two ranks' shares of a step: {disjoint}"
    )
```

</details>

```text
rank 0: 18 batches of 32, val acc 0.53
rank 0: resumed after batch 9, the same rows as the first run: True
world size 1: no row is in two ranks' shares of a step: True
```

Why does the checkpoint at optimiser step 5 come after nine batches? With
`accumulate_grad_batches=2`, the first six batches give three updates. Lightning
also applies an update for the seventh and final batch of the epoch. The first
two batches of the next epoch bring the total to five updates.

## Lightning Fabric

Fabric lets you write the loop. Iterate over the pipeline directly and include
`pipe.state_dict()` in the dictionary you pass to `fabric.save`. Fabric rebuilds
dataclasses when saving, so passing the frozen `Pipeline` object itself can fail.

Run `python trainer_fabric.py`. Add `--devices 2 --cpu` to try two processes.

<details markdown="1">
<summary>Show trainer_fabric.py</summary>

```python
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

files = sorted(glob.glob("data/images/*/*.jpg"))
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
    batches = pipe.steps()  # (endless: epochs follow one another)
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
resumed = train(resume="ckpt-fabric/step5.ckpt")
same = all(
    np.array_equal(a, b) for a, b in zip(first[10:], resumed, strict=True)
)
assert same
print(
    f"rank {fabric.global_rank}: {len(first)} batches of {len(first[0])}; resumed at batch 10, same rows: {same}"
)
```

</details>

```text
world size 1: no row is in two ranks' shares of a step: True
rank 0: 20 batches of 32; resumed at batch 10, same rows: True
```

## Hugging Face Accelerate

Pass the model and optimiser to `accelerator.prepare`. Register the pipeline
with `accelerator.register_for_checkpointing(pipe)` so that `save_state` and
`load_state` include its position.

Use a fresh process for the restart. The accelerator retains the objects
you register with it. The first command saves the checkpoint and the second
compares the remaining rows with the original run.

```bash
python trainer_accelerate.py --cpu
python trainer_accelerate.py --cpu --resume ckpt-accelerate/step5
```

<details markdown="1">
<summary>Show trainer_accelerate.py</summary>

```python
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
```

</details>

```text
rank 0: 20 batches of 32, state saved at optimizer step 5 (batch 10)
world size 1: no row is in two ranks' shares of a step: True
rank 0: resumed at batch 10, the same rows as the first run: True
```

For several GPUs, launch the same script with `torchrun` or
`accelerate launch --multi_gpu --num_processes 4 trainer_accelerate.py`.

## Transformers `Trainer`

Override `get_train_dataloader` and `get_eval_dataloader` to return the
Forebay loaders. In `compute_loss`, read the images and labels from the batch
dictionary. Set `label_names=["label"]` so evaluation calls `compute_loss`,
and supply the validation pipeline as `eval_dataset`.

A callback saves the loader state beside the model checkpoint. On restart the
trainer measures the full epoch before the callback restores that state.
Afterwards it expects `len(loader)` to count only the remaining batches.
Use `forebay.Epochs(pipe, length=forebay.EpochLength.LEFT)`.

The restored pipeline already points at the next batch. To keep the trainer
from advancing it again, the script checks which interface is available.

- With `get_resumed_dataloader`, the subclass checks the trainer's batch count
  against the pipeline's position and returns the restored loader. This keeps
  the trainer's gradient accumulation aligned with the epoch.
- With older releases that lack this method, it sets `ignore_data_skip=True`.

Try a restart in a single process.

```bash
python trainer_transformers.py --cpu
python trainer_transformers.py --cpu --resume ckpt-hf/checkpoint-5
```

<details markdown="1">
<summary>Show trainer_transformers.py</summary>

```python
import argparse
import glob
import os
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    PrinterCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

import forebay

parser = argparse.ArgumentParser()
parser.add_argument("--cpu", action="store_true")
parser.add_argument(
    "--resume", help="a checkpoint folder of an earlier run, to continue from"
)
# (ranks come from the launcher: torchrun --nproc_per_node N ...)
args = parser.parse_args()

STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
targs = TrainingArguments(
    output_dir="ckpt-hf",
    max_steps=10,
    gradient_accumulation_steps=2,
    learning_rate=3e-3,
    save_steps=5,
    eval_strategy="steps",
    eval_steps=5,
    # (on resume the pipeline continues from its saved step, so nothing is
    # skipped: Transformers 5 counts the batches already trained and asks
    # get_resumed_dataloader below for the rest; Transformers 4 is told there is
    # nothing to skip)
    ignore_data_skip=not hasattr(Trainer, "get_resumed_dataloader"),
    # (forebay's key: evaluation then goes through compute_loss)
    label_names=["label"],
    use_cpu=args.cpu,
    report_to=[],
    logging_strategy="no",
    disable_tqdm=True,
)
files = sorted(glob.glob("data/images/*/*.jpg"))
# (indexed once, by the main process, before the others read it)
with targs.main_process_first():
    if not os.path.exists("data/hf_train/_forebay"):
        forebay.index.files(
            "data/hf_train",
            [f for i, f in enumerate(files) if i % 8],
            fields_from_path=forebay.index.PARENT,
        )
        forebay.index.files(
            "data/hf_val",
            [f for i, f in enumerate(files) if i % 8 == 0],
            fields_from_path=forebay.index.PARENT,
        )


def pipeline(dataset: str, train: bool) -> forebay.Pipeline:
    # The plan's rank is the Trainer's: forebay gives each process its share of
    # every global batch.
    world_size, rank = targs.world_size, targs.process_index
    if train:
        plan = forebay.Plan(
            forebay.Dataset(dataset),
            global_batch_size=32,
            seed=0,
            world_size=world_size,
            rank=rank,
        )
        ops = (
            forebay.RandomResizedCrop(64),
            forebay.HFlip(),
            forebay.Normalize(*STATS),
        )
    else:
        plan = forebay.Plan(
            forebay.Dataset(dataset), global_batch_size=16, seed=0,
            world_size=world_size, rank=rank,
            shuffle=forebay.Shuffle.NONE, last=forebay.Last.PARTIAL,
        )  # fmt: skip
        ops = (
            forebay.Resize(73),
            forebay.CenterCrop(64),
            forebay.Normalize(*STATS),
        )
    return (
        forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
        .transform(*ops)
        .to_torch(targs.device)
    )


class ForebayTrainer(Trainer):
    """The Trainer with forebay's batches: the pipelines replace the datasets,
    samplers and DataLoaders."""

    def __init__(
        self, *a: Any, train: forebay.Epochs, val: forebay.Epochs, **kw: Any
    ) -> None:
        super().__init__(*a, **kw)
        self.train_batches, self.val_batches, self.rows = train, val, []

    def get_train_dataloader(self) -> Any:
        return self.train_batches

    def get_eval_dataloader(self, eval_dataset: Any = None) -> Any:
        return self.val_batches

    def get_resumed_dataloader(self, dataloader: Any, num_batches: int) -> Any:
        # The Trainer resumes num_batches into the epoch; the pipeline is
        # already there (PipelineState loaded it).
        pipe = dataloader.pipe
        done = (
            pipe.state_dict()["step"]
            - pipe.plan.epoch_bounds(dataloader.epoch)[0]
        )
        assert done == num_batches, (done, num_batches)
        return dataloader

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        if model.training:
            self.rows.append(np.asarray(inputs["row"]))
        logits = model(inputs["image"])
        loss = F.cross_entropy(logits, inputs["label"])
        return (loss, {"logits": logits}) if return_outputs else loss


class PipelineState(TrainerCallback):
    """Keeps the pipeline's position in every checkpoint, and restores it when
    the Trainer resumes."""

    def __init__(self, batches: forebay.Epochs, resume: str | None) -> None:
        self.batches, self.resume = batches, resume

    def on_save(
        self, args: TrainingArguments, state: Any, control: Any, **kw: Any
    ) -> None:
        if state.is_world_process_zero:
            torch.save(
                self.batches.state_dict(),
                f"{args.output_dir}/checkpoint-{state.global_step}/forebay.pt",
            )

    def on_train_begin(
        self, args: TrainingArguments, state: Any, control: Any, **kw: Any
    ) -> None:
        if (
            self.resume
            # (after the Trainer measured the epoch: the length it plans with is
            # the full one)
        ):
            self.batches.load_state_dict(
                torch.load(f"{self.resume}/forebay.pt")
            )


torch.manual_seed(0)
model = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
    nn.Flatten(), nn.Linear(32, 4),
)  # fmt: skip
# forebay.Epochs is the dataloader: the epoch the Trainer sets (set_epoch), its
# length after a resume (LEFT: the steps left in that epoch, which is what the
# Trainer runs of it), batch dicts, and the epoch and position as state.
train, val = (
    forebay.Epochs(
        pipeline("data/hf_train", train=True), length=forebay.EpochLength.LEFT
    ),
    forebay.Epochs(pipeline("data/hf_val", train=False), advance=False),
)
trainer = ForebayTrainer(
    model=model,
    args=targs,
    train=train,
    val=val,
    # (the Trainer wants one to evaluate every eval_steps; get_eval_dataloader
    # returns it)
    eval_dataset=val,
    callbacks=[PipelineState(train, args.resume)],
)
# (the Trainer's own log lines: this example prints its own)
trainer.remove_callback(PrinterCallback)
trainer.train(resume_from_checkpoint=args.resume)
rows = np.stack(trainer.rows)
rank = targs.process_index
if not args.resume:
    np.save(f"ckpt-hf/rows-{rank}.npy", rows)
    loss = trainer.evaluate()["eval_loss"]
    print(
        f"rank {rank}: {len(rows)} batches of {rows.shape[1]}, eval loss {loss:.2f}, checkpoint at step 5"
    )
    trainer.accelerator.wait_for_everyone()
    if trainer.is_world_process_zero():
        # (every process's rows: one array of ranks x batches x rows)
        everyone = np.stack(
            [np.load(f"ckpt-hf/rows-{r}.npy") for r in range(targs.world_size)]
        )
        steps = everyone.swapaxes(0, 1)
        disjoint = all(len(np.unique(s)) == s.size for s in steps)
        assert disjoint
        print(
            f"world size {targs.world_size}: no row is in two ranks' shares of a step: {disjoint}"
        )
else:
    first = np.load(f"ckpt-hf/rows-{rank}.npy")
    done = len(first) - len(rows)
    same = np.array_equal(first[done:], rows)
    assert same
    print(
        f"rank {rank}: resumed after batch {done}, the same rows as the first run: {same}"
    )

# (PyTorch asks for this before exit: its gloo threads can abort a process that ends without it)
if torch.distributed.is_initialized():
    torch.distributed.destroy_process_group()
```

</details>

```text
rank 0: 18 batches of 32, eval loss 1.10, checkpoint at step 5
world size 1: no row is in two ranks' shares of a step: True
rank 0: resumed after batch 9, the same rows as the first run: True
```

Use `torchrun --nproc-per-node=4 trainer_transformers.py` to check that four
GPUs receive distinct samples.

## Causal language models

For next-token prediction, the target at each position is the next token
in the sequence. Forebay supplies `seq_len + 1` tokens per row. The
[language model guide](https://forebay.readthedocs.io/en/latest/guides/language-models/#supervised-fine-tuning) illustrates
how a loss mask selects the response.

### Shift the targets once

The following excerpt assumes a model that accepts `shift_labels` and a batch
with `loss_mask` and `position_ids`. The input slice drops the last token.
The target slice drops the first token and replaces ignored targets with `-100`.

```python
tokens = batch["tokens"]
inputs = tokens[:, :-1]
targets = tokens[:, 1:].masked_fill(batch["loss_mask"] == 0, -100)

out = model(
    input_ids=inputs,
    labels=targets,
    shift_labels=targets,
    position_ids=batch["position_ids"].long(),
    use_cache=False,
)
```

A Hugging Face causal model normally shifts `labels` internally. If you give
it these targets as `labels` alone, it can learn to predict two tokens ahead.
Pass `shift_labels=targets` to use the existing shift and `labels=targets` to
request a loss. Check that your model forwards `shift_labels` to its loss
function.

When you pack several documents together, also check attention at document
boundaries. The Transformers examples use `position_ids` without an attention
mask or a cache (`use_cache=False`) for SDPA or eager attention. For a
variable-length FlashAttention kernel, use [`cu_seqlens`](https://forebay.readthedocs.io/en/latest/guides/language-models/#document-boundaries).

### Prepare the example data

Run `python make_toy_lm.py` once in a fresh directory. It creates
`data/lm-tok` and `data/lm-tokenizer.json` from short questions and answers.
The next three scripts train a small Llama model from scratch using those files.

<details markdown="1">
<summary>Show make_toy_lm.py</summary>

```python
# A toy supervised fine-tuning set, tokenized into data/lm-tok: prompt /
# response records and a word-level tokenizer (data/lm-tokenizer.json), so that
# the language-model examples need no download.
import json
import os

from tokenizers import Tokenizer, models, pre_tokenizers

import forebay

words = [
    "[PAD]",
    "[EOS]",
    "what",
    "is",
    "two",
    "plus",
    "three",
    "four",
    "five",
    "minus",
    "one",
    "six",
]
tokenizer = Tokenizer(
    models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[PAD]")
)
tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
os.makedirs("data", exist_ok=True)
tokenizer.save("data/lm-tokenizer.json")
pairs = [
    ("what is two plus three", "five"),
    ("what is five minus one", "four"),
    ("two plus four", "six"),
]
with open("data/lm.jsonl", "w") as f:
    for q, a in pairs * 200:
        f.write(json.dumps({"prompt": q, "response": a}) + "\n")
# The prompt's ids count 0 in the loss mask; the response's and the
# end-of-document id (1) count 1.
forebay.ingest.tokenize(
    "data/lm-tok",
    "data/lm.jsonl",
    tokenizer,
    column="response",
    prompt="prompt",
    eos=1,
    overwrite=True,
)
```

</details>

### A plain loop

Run `python trainer_causal_lm.py` on a CUDA GPU. The script checks the model's
loss against a masked cross-entropy calculation. It then compares the summed
loss for packed documents with the sum for documents processed separately.

<details markdown="1">
<summary>Show trainer_causal_lm.py</summary>

```python
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, LlamaConfig

import forebay

# data/lm-tok: packed prompt / response records, from make_toy_lm.py.
dataset = forebay.Dataset("data/lm-tok")
plan = forebay.Plan(
    dataset,
    global_batch_size=8,
    seed=0,
    units=forebay.TokenWindows(32, packing=forebay.DocumentPacking(pad_id=0)),
)
pipe = forebay.Pipeline(
    plan,
    forebay.Tokens(
        loss_mask=True, documents=forebay.Documents(position_ids=True)
    ),
).to_torch("cuda")

torch.manual_seed(0)
vocab = Tokenizer.from_file("data/lm-tokenizer.json").get_vocab_size()
config = LlamaConfig(
    vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64,
)  # fmt: skip
model = AutoModelForCausalLM.from_config(config).to("cuda")
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)


def forward(batch: forebay.Batch) -> tuple[torch.Tensor, torch.Tensor]:
    """The model's loss over forebay's targets, and its logits."""
    t = batch["tokens"]  # (B, seq_len + 1): not shifted
    inputs, targets = t[:, :-1], t[:, 1:]
    # The targets that count, already shifted: shift_labels tells the model not
    # to shift them again. (labels= is what makes it compute a loss;
    # shift_labels takes its place.)
    labels = targets.masked_fill(batch["loss_mask"] == 0, -100)
    out = model(
        input_ids=inputs,
        # (packed documents attend only within themselves)
        position_ids=batch["position_ids"].long(),
        labels=labels,
        shift_labels=labels,
        # (with a cache, the model ignores the documents in position_ids)
        use_cache=False,
    )
    return out.loss, out.logits


step, batch = next(pipe.steps())
loss, logits = forward(batch)
t, mask = batch["tokens"], batch["loss_mask"]
# The reference: cross-entropy of every target, weighted by the loss mask, over
# the counted targets.
per_target = F.cross_entropy(
    logits.flatten(0, 1).float(), t[:, 1:].flatten(), reduction="none"
)
reference = (per_target * mask.flatten()).sum() / mask.sum()
torch.testing.assert_close(loss, reference)
print(f"loss {loss.item():.4f} = explicit cross-entropy {reference.item():.4f}")

# Each packed document trains as it would alone: its summed loss equals the
# documents' run one by one.
with torch.no_grad():
    alone = 0.0
    for i in range(t.shape[0]):
        # (each document, and the padding, starts at position 0)
        starts = (
            batch["position_ids"][i] == 0
        ).nonzero().flatten().tolist() + [t.shape[1] - 1]
        for a, b in zip(starts, starts[1:]):
            doc = model(input_ids=t[i : i + 1, a:b], use_cache=False).logits[0]
            ce = F.cross_entropy(
                doc.float(), t[i, a + 1 : b + 1], reduction="none"
            )
            alone += (ce * mask[i, a:b]).sum().item()
torch.testing.assert_close(
    alone, (reference * mask.sum()).item(), rtol=1e-5, atol=1e-4
)
print(f"summed loss of the packed documents: {alone:.3f}, the same as apart")

for step, batch in pipe.steps():
    loss, _ = forward(batch)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    if step == 99:
        break
print(f"loss after 100 steps: {loss.item():.3f}")
```

</details>

```text
loss 2.4985 = explicit cross-entropy 2.4985
summed loss of the packed documents: 209.878, the same as apart
loss after 100 steps: 0.045
```

### The Transformers `Trainer`

Use `.map` to supply `input_ids` and `labels`. Set ignored targets to `-100`.
When accumulating gradients, the trainer uses `labels` to count supervised
targets across the micro-batches and ranks in each optimiser step. Dividing
the summed loss by that count gives every supervised token equal weight.

Run `python trainer_transformers_lm.py`. The script takes four optimiser
steps of two micro-batches each. It compares the final weights with a plain
loop and with a run [resumed from a checkpoint](https://forebay.readthedocs.io/en/latest/guides/trainers/#transformers-trainer).

<details markdown="1">
<summary>Show trainer_transformers_lm.py</summary>

```python
from typing import Any

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import (
    AutoModelForCausalLM,
    LlamaConfig,
    PrinterCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

import forebay

targs = TrainingArguments(
    output_dir="ckpt-hf-lm",
    max_steps=4,
    gradient_accumulation_steps=2,
    learning_rate=1e-3,
    lr_scheduler_type="constant",
    optim="adamw_torch",
    save_steps=2,
    # (on resume the pipeline continues from its saved step: see
    # trainer_transformers.py)
    ignore_data_skip=not hasattr(Trainer, "get_resumed_dataloader"),
    report_to=[],
    logging_strategy="no",
    disable_tqdm=True,
)


def model_keys(batch: forebay.Batch) -> forebay.Batch:
    """Add the keys a causal LM and the Trainer read: labels are forebay's
    targets, already shifted."""
    t = batch["tokens"]
    labels = t[:, 1:].masked_fill(batch["loss_mask"] == 0, -100)
    # (the Trainer counts labels != -100 into num_items_in_batch)
    return {**batch, "input_ids": t[:, :-1], "labels": labels}


def pipeline() -> forebay.Pipeline:
    # data/lm-tok: packed prompt / response records, from make_toy_lm.py.
    plan = forebay.Plan(
        forebay.Dataset("data/lm-tok"), global_batch_size=8, seed=0,
        world_size=targs.world_size, rank=targs.process_index,
        units=forebay.TokenWindows(32, packing=forebay.DocumentPacking(pad_id=0)),
    )  # fmt: skip
    return (
        forebay.Pipeline(
            plan,
            forebay.Tokens(
                loss_mask=True, documents=forebay.Documents(position_ids=True)
            ),
        )
        .map(model_keys)
        .to_torch(targs.device)
    )


def model() -> torch.nn.Module:
    torch.manual_seed(0)
    lm = LlamaConfig(
        vocab_size=Tokenizer.from_file("data/lm-tokenizer.json").get_vocab_size(),
        hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, max_position_embeddings=64,
    )  # fmt: skip
    return AutoModelForCausalLM.from_config(lm)


class ForebayTrainer(Trainer):
    """The Trainer with a forebay pipeline in place of the dataset, sampler,
    collator and DataLoader."""

    def __init__(self, *a: Any, batches: forebay.Epochs, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.batches = batches

    def get_train_dataloader(self) -> Any:
        return self.batches

    def get_resumed_dataloader(self, dataloader: Any, num_batches: int) -> Any:
        return dataloader  # (the pipeline is already at the saved step)

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        # Only the model's keys. shift_labels: the labels are shifted already,
        # so the model must not shift them; use_cache=False: with a cache the
        # model ignores the documents in position_ids. The Trainer's own
        # compute_loss then divides the summed loss by num_items_in_batch: the
        # counted targets of the whole optimizer step, over every micro-batch
        # and rank.
        model_inputs = {
            "input_ids": inputs["input_ids"],
            "position_ids": inputs["position_ids"].long(),
            "labels": inputs["labels"],
            "shift_labels": inputs["labels"],
            "use_cache": False,
        }
        return super().compute_loss(
            model, model_inputs, return_outputs, num_items_in_batch
        )


class PipelineState(TrainerCallback):
    """Keeps the pipeline's position in every checkpoint, and restores it when
    the Trainer resumes."""

    def __init__(self, batches: forebay.Epochs, resume: str | None) -> None:
        self.batches, self.resume = batches, resume

    def on_save(
        self, args: TrainingArguments, state: Any, control: Any, **kw: Any
    ) -> None:
        if state.is_world_process_zero:
            path = (
                f"{args.output_dir}/checkpoint-{state.global_step}/forebay.pt"
            )
            torch.save(self.batches.state_dict(), path)

    def on_train_begin(
        self, args: TrainingArguments, state: Any, control: Any, **kw: Any
    ) -> None:
        if self.resume:
            self.batches.load_state_dict(
                torch.load(f"{self.resume}/forebay.pt")
            )


def train(resume: str | None = None) -> torch.nn.Module:
    batches = forebay.Epochs(pipeline(), length=forebay.EpochLength.LEFT)
    trainer = ForebayTrainer(
        model=model(),
        args=targs,
        batches=batches,
        callbacks=[PipelineState(batches, resume)],
    )
    trainer.remove_callback(PrinterCallback)
    trainer.train(resume_from_checkpoint=resume)
    return trainer.model


trained = train()

# The reference: the same batches in a plain loop, each optimizer step's loss
# the cross-entropy of its counted targets summed over its two micro-batches and
# divided by their number.
reference = model().to(targs.device)
optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3, weight_decay=0.0)
batches = pipeline().steps()
for _ in range(4):
    group = [next(batches)[1] for _ in range(2)]
    counted = sum(b["loss_mask"].sum() for b in group)
    for b in group:
        t = b["tokens"]
        pos = b["position_ids"].long()
        logits = reference(
            input_ids=t[:, :-1], position_ids=pos, use_cache=False
        ).logits
        ce = F.cross_entropy(
            logits.flatten(0, 1), t[:, 1:].flatten(), reduction="none"
        )
        ((ce * b["loss_mask"].flatten()).sum() / counted).backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), targs.max_grad_norm)
    optimizer.step()
    optimizer.zero_grad()
for (name, a), b in zip(trained.named_parameters(), reference.parameters()):
    torch.testing.assert_close(a, b, msg=name)
print("Trainer and the explicit loss trained the same weights")

resumed = train(resume="ckpt-hf-lm/checkpoint-2")
for a, b in zip(trained.parameters(), resumed.parameters()):
    torch.testing.assert_close(a, b)
print(
    "resumed from step 2: the same weights as the run that was not interrupted"
)
```

</details>

```text
Trainer and the explicit loss trained the same weights
resumed from step 2: the same weights as the run that was not interrupted
```

### TRL's `SFTTrainer`

Forebay already tokenised and packed the documents. Set
`SFTConfig(dataset_kwargs={"skip_prepare_dataset": True})` to skip TRL's
preparation and supply a one-row placeholder for the required `train_dataset`.

TRL uses `labels` and `shift_labels` and divides the summed loss by
`num_items_in_batch`. The script sets `bf16=False` for comparison with a
float32 reference. Run `python trainer_trl.py`. The script selects the CPU
if the GPU lacks the compute capability needed by TRL's loss kernel.

<details markdown="1">
<summary>Show trainer_trl.py</summary>

```python
from typing import Any

import datasets
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import (
    AutoModelForCausalLM,
    LlamaConfig,
    PreTrainedTokenizerFast,
    PrinterCallback,
)
from trl import SFTConfig, SFTTrainer

import forebay

config = SFTConfig(
    output_dir="ckpt-trl",
    max_steps=4,
    gradient_accumulation_steps=2,
    learning_rate=1e-3,
    lr_scheduler_type="constant",
    optim="adamw_torch",
    # (float32, as the reference below trains: SFTConfig's default is bfloat16)
    bf16=False,
    # forebay tokenizes and packs: TRL's own preparation of the dataset is
    # turned off
    dataset_kwargs={"skip_prepare_dataset": True},
    report_to=[],
    logging_strategy="no",
    save_strategy="no",
    disable_tqdm=True,
    # (TRL's GPU loss kernel needs compute capability 8.0: on older GPUs this
    # toy model trains on the CPU)
    use_cpu=not torch.cuda.is_available()
    or torch.cuda.get_device_capability() < (8, 0),
)


def model_keys(batch: forebay.Batch) -> forebay.Batch:
    """Add the keys a causal LM and the Trainer read: labels are forebay's
    targets, already shifted."""
    t = batch["tokens"]
    labels = t[:, 1:].masked_fill(batch["loss_mask"] == 0, -100)
    # (the Trainer counts labels != -100 into num_items_in_batch)
    return {**batch, "input_ids": t[:, :-1], "labels": labels}


def pipeline() -> forebay.Pipeline:
    # data/lm-tok: packed prompt / response records, from make_toy_lm.py.
    plan = forebay.Plan(
        forebay.Dataset("data/lm-tok"), global_batch_size=8, seed=0,
        world_size=config.world_size, rank=config.process_index,
        units=forebay.TokenWindows(32, packing=forebay.DocumentPacking(pad_id=0)),
    )  # fmt: skip
    return (
        forebay.Pipeline(
            plan,
            forebay.Tokens(
                loss_mask=True, documents=forebay.Documents(position_ids=True)
            ),
        )
        .map(model_keys)
        .to_torch(config.device)
    )


def model() -> torch.nn.Module:
    torch.manual_seed(0)
    lm = LlamaConfig(
        vocab_size=Tokenizer.from_file("data/lm-tokenizer.json").get_vocab_size(),
        hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, max_position_embeddings=64,
    )  # fmt: skip
    return AutoModelForCausalLM.from_config(lm)


class ForebaySFTTrainer(SFTTrainer):
    """TRL's SFTTrainer with a forebay pipeline in place of the dataset, its
    preparation, the collator and DataLoader."""

    def __init__(self, *a: Any, batches: forebay.Epochs, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.batches = batches

    def get_train_dataloader(self) -> Any:
        return self.batches

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        # The keys TRL's collator would give it, and shift_labels: TRL scores
        # pre-shifted labels without shifting them again. TRL divides the summed
        # loss by num_items_in_batch, which the Trainer counts from labels.
        model_inputs = {
            "input_ids": inputs["input_ids"],
            "position_ids": inputs["position_ids"].long(),
            "labels": inputs["labels"],
            "shift_labels": inputs["labels"],
        }
        return super().compute_loss(
            model, model_inputs, return_outputs, num_items_in_batch
        )


tokenizer = PreTrainedTokenizerFast(
    tokenizer_file="data/lm-tokenizer.json",
    pad_token="[PAD]",
    eos_token="[EOS]",
)
batches = forebay.Epochs(pipeline(), length=forebay.EpochLength.LEFT)
trainer = ForebaySFTTrainer(
    model=model(),
    args=config,
    # (SFTTrainer requires a dataset; forebay's pipeline replaces it, so a
    # one-row placeholder stands in)
    train_dataset=datasets.Dataset.from_dict({"input_ids": [[0]]}),
    processing_class=tokenizer,
    batches=batches,
)
trainer.remove_callback(PrinterCallback)
trainer.train()
trained = trainer.model

# The reference: the same batches in a plain loop, each optimizer step's loss
# the cross-entropy of its counted targets summed over its two micro-batches and
# divided by their number.
reference = model().to(config.device)
optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3, weight_decay=0.0)
batches = pipeline().steps()
for _ in range(4):
    group = [next(batches)[1] for _ in range(2)]
    counted = sum(b["loss_mask"].sum() for b in group)
    for b in group:
        t = b["tokens"]
        pos = b["position_ids"].long()
        logits = reference(
            input_ids=t[:, :-1], position_ids=pos, use_cache=False
        ).logits
        ce = F.cross_entropy(
            logits.flatten(0, 1), t[:, 1:].flatten(), reduction="none"
        )
        ((ce * b["loss_mask"].flatten()).sum() / counted).backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), config.max_grad_norm)
    optimizer.step()
    optimizer.zero_grad()
for (name, a), b in zip(trained.named_parameters(), reference.parameters()):
    torch.testing.assert_close(a, b, msg=name)
print("SFTTrainer and the explicit loss trained the same weights")
```

</details>

```text
SFTTrainer and the explicit loss trained the same weights
```

## Keras 3

Use the PyTorch backend so that Keras can consume the tensors directly.
Pass `fit` a generator and set `steps_per_epoch` to the length of a Forebay
epoch. The script saves the pipeline position at an epoch boundary because
`initial_epoch` restarts training at the beginning of an epoch.

Run `python trainer_keras.py`. After restarting at epoch 1, the script
compares the last two epochs with the original three-epoch run.

<details markdown="1">
<summary>Show trainer_keras.py</summary>

```python
import glob
import os
from collections.abc import Iterator
from typing import Any

# (Keras 3 on PyTorch: forebay's tensors are its tensors)
os.environ.setdefault("KERAS_BACKEND", "torch")

import keras
import numpy as np
import torch

import forebay

files = sorted(glob.glob("data/images/*/*.jpg"))
if not os.path.exists("data/ks_train/_forebay"):
    forebay.index.files(
        "data/ks_train",
        [f for i, f in enumerate(files) if i % 8],
        fields_from_path=forebay.index.PARENT,
    )
    forebay.index.files(
        "data/ks_val",
        [f for i, f in enumerate(files) if i % 8 == 0],
        fields_from_path=forebay.index.PARENT,
    )
STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
device = "cuda:0" if torch.cuda.is_available() else "cpu"


def pipeline(dataset: str, train: bool) -> forebay.Pipeline:
    if train:
        plan = forebay.Plan(
            forebay.Dataset(dataset), global_batch_size=32, seed=0
        )
        ops = (
            forebay.RandomResizedCrop(64),
            forebay.HFlip(),
            forebay.Normalize(*STATS),
        )
    else:
        plan = forebay.Plan(
            forebay.Dataset(dataset),
            global_batch_size=16,
            seed=0,
            shuffle=forebay.Shuffle.NONE,
            last=forebay.Last.PARTIAL,
        )
        ops = (
            forebay.Resize(73),
            forebay.CenterCrop(64),
            forebay.Normalize(*STATS),
        )
    return (
        forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
        .transform(*ops)
        .to_torch(device)
    )


def batches(
    pipe: forebay.Pipeline, rows: list[np.ndarray]
) -> Iterator[tuple[Any, Any]]:
    """The pipeline as Keras's data: `(images, labels)`, NHWC as Keras's layers
    take them, epoch after epoch (an epoch of fit() is `pipe.plan.steps()`
    of them)."""
    for _, b in pipe.steps():
        rows.append(np.asarray(b["row"]))
        yield b["image"].permute(0, 2, 3, 1), b["label"]


def evaluation(pipe: forebay.Pipeline) -> Iterator[tuple[Any, Any]]:
    """The evaluation set, one pass per validation run (validation_steps of
    them)."""
    while True:
        for _, b in pipe.epoch(0):
            yield b["image"].permute(0, 2, 3, 1), b["label"]


class SaveAtEpochEnd(keras.callbacks.Callback):
    """Saves the model and the pipeline's position at the end of epoch `at`:
    fit() resumes at an epoch's start (initial_epoch), so that is where the
    pipeline's position is kept."""

    def __init__(self, pipe: forebay.Pipeline, at: int, path: str) -> None:
        super().__init__()
        self.pipe, self.at, self.path = pipe, at, path

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        if epoch + 1 == self.at:
            self.model.save(self.path + ".keras")
            torch.save(self.pipe.state_dict(), self.path + ".pt")


def model() -> keras.Model:
    keras.utils.set_random_seed(0)
    m = keras.Sequential([
        keras.Input((64, 64, 3)),
        keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
        keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(4),
    ])  # fmt: skip
    m.compile(
        keras.optimizers.AdamW(3e-3),
        keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return m


train_pipe, val_pipe = (
    pipeline("data/ks_train", True),
    pipeline("data/ks_val", False),
)
steps, rows = train_pipe.plan.steps(0), []
m = model()
hist = m.fit(
    batches(train_pipe, rows),
    epochs=3,
    steps_per_epoch=steps,
    verbose=0,
    shuffle=False,  # (forebay shuffles)
    validation_data=evaluation(val_pipe),
    validation_steps=val_pipe.plan.steps(0),
    callbacks=[SaveAtEpochEnd(train_pipe, 1, "ckpt-keras-epoch1")],
)
print(
    f"{len(rows)} batches of {len(rows[0])}, val accuracy {hist.history['val_accuracy'][-1]:.2f}"
)

# Resume after epoch 1: the saved model, and a new pipeline at the saved step;
# fit epochs 1 and 2 again.
again, more = pipeline("data/ks_train", True), []
again.load_state_dict(torch.load("ckpt-keras-epoch1.pt"))
m = keras.models.load_model("ckpt-keras-epoch1.keras")
m.fit(
    batches(again, more),
    epochs=3,
    initial_epoch=1,
    steps_per_epoch=steps,
    verbose=0,
    shuffle=False,
)
same = all(
    np.array_equal(a, b) for a, b in zip(rows[steps:], more, strict=True)
)
assert same
print(
    f"resumed after epoch 0: {len(more)} more batches, the same rows as the first run: {same}"
)
```

</details>

```text
21 batches of 32, val accuracy 0.88
resumed after epoch 0: 14 more batches, the same rows as the first run: True
```

## JAX and Flax

`to_jax(device)` delivers each process's share of the batch.
`jax.make_array_from_process_local_data` combines those shares into a global
`jax.Array` distributed over the mesh's `data` axis. The example uses `Auto`
mesh axes so JAX can choose how to distribute the gradients.

Run `python trainer_jax.py --cpu` for one process. To try two on the same
machine, run the script in separate terminals with `--cpu --processes 2` and
a different `--process-id` (0 or 1) in each. For several hosts, replace
`localhost` in `jax.distributed.initialize` with the first host's address.

<details markdown="1">
<summary>Show trainer_jax.py</summary>

```python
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

files = sorted(glob.glob("data/images/*/*.jpg"))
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
    for _, b in pipe.steps():  # (endless: epochs follow one another)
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
```

</details>

```text
process 0: 20 batches of 32; resumed after batch 10, same rows: True
world size 1: no row is in two ranks' shares of a step: True
```

The checkpoint stores the model and optimiser as host arrays alongside
`pipe.state_dict()`. With Orbax, save the same pipeline state alongside the
arrays.

## How these are checked

The documentation's tests run every script as shown, and `python/tests/test_trainers.py` also runs the Lightning, Fabric,
Accelerate, `Trainer` and JAX scripts in two CPU processes. The tests check that no two ranks read the same row within a
step, and that resumed runs train on the rows of uninterrupted ones.

Resuming the `Trainer` is tested in one process only. With several CPU processes, it saves the optimizer state on a device
named `cpu:0`, which `torch.load` cannot restore. The language model scripts also run in one process.

| package | version tested |
|---|---|
| PyTorch | 2.14.1 |
| Lightning | 2.6.6 |
| Accelerate | 1.16.0 |
| Transformers | 4.57.6 |
| TRL | 1.20.0 |
| Keras | 3.16.0 |
| JAX | 0.12.1 |
| Flax | 0.12.12 |
| Optax | 0.2.9 |
