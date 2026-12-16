# Training frameworks: the tested examples

Extracted from "Training frameworks" (https://forebay.readthedocs.io/en/latest/guides/trainers/) by `build_references.py`, with each example script written out in full (in forebay's repository: `docs/snippets/trainer_*.py`, run by the docs' tests and `python/tests/test_trainers.py`). The online page is the current version. Each image script trains on the docs' toy images and checks two things: no row is in two ranks' shares of a step, and a resumed run trains on the rows of the uninterrupted one. Each causal language model script checks the weights it trains against a plain loop with an explicit cross-entropy of the same targets. Use `help(...)` on the installed package for exact signatures.

## What every framework needs

- **forebay shards, the framework does not.** Build the plan with the framework's world size and rank,
  `Plan(world_size=world_size, rank=rank)`. Turn off the framework's own sharding (Lightning's
  `use_distributed_sampler=False`), and do not pass the pipeline to a call that wraps DataLoaders
  (`fabric.setup_dataloaders`, `accelerator.prepare`).
- **Batches are already on the device.** `to_torch(device)` with the framework's device for this rank
  (`trainer.strategy.root_device`, `fabric.device`, `accelerator.device`, `TrainingArguments.device`).
  The framework's own move to the device then has nothing to do.
- **`Plan(global_batch_size=)` is the global batch**, over every rank: each rank gets `batch // world_size`.
- **The pipeline's position goes into the checkpoint, next to the weights.** `pipe.state_dict()` is the
  step the training loop has consumed, and `pipe.load_state_dict()` makes the pipeline continue from it.
  The same seed then gives the same samples and the same augmentation draws. Save at an optimizer step:
  a framework that fetches a gradient-accumulation group ahead has trained on all of it by then.
- **Evaluation is its own finite pipeline**, with `last=forebay.Last.PARTIAL` and `pipe.epoch(0)` for
  each pass over the set.
- **Trainers that take a data loader get `forebay.Epochs`.** It is the pipeline as a torch
  `DataLoader` looks to a trainer, with no trainer imported: each pass yields one epoch's batch dicts and moves to
  the next, `len()` is the epoch's steps, `set_epoch(e)` chooses the epoch, and `state_dict()` / `load_state_dict()` hold the epoch and position for checkpoints.
  `advance=False` keeps an evaluation set on one epoch. After a resume, `len()` is the whole epoch by default, as
  a `DataLoader`'s, which is what Lightning expects; `length=forebay.EpochLength.LEFT` makes it the steps left,
  which is what the Transformers `Trainer` runs. Its `repr()` shows the epoch's policy: the plan's `last`
  and the pipeline's `max_failures`.

| Framework | How batches go in | Where the position is saved | Several processes |
|---|---|---|---|
| [PyTorch Lightning](https://forebay.readthedocs.io/en/latest/guides/trainers/#pytorch-lightning) | a `forebay.Epochs` from the DataModule | Lightning's checkpoint, from `Epochs.state_dict` | `devices=N` |
| [Lightning Fabric](https://forebay.readthedocs.io/en/latest/guides/trainers/#lightning-fabric) | your loop over the pipeline | `fabric.save`, with `pipe.state_dict()` | `devices=N` |
| [Accelerate](https://forebay.readthedocs.io/en/latest/guides/trainers/#hugging-face-accelerate) | your loop over the pipeline | `accelerator.save_state`, as a registered object | `accelerate launch`, `torchrun` |
| [Transformers `Trainer`](https://forebay.readthedocs.io/en/latest/guides/trainers/#transformers-trainer) | `get_train_dataloader` returns a `forebay.Epochs` | a callback, next to each checkpoint | `torchrun` |
| [Causal language models](https://forebay.readthedocs.io/en/latest/guides/trainers/#causal-language-models) | a plain loop, the `Trainer` or TRL's `SFTTrainer`, with the targets mapped to `labels` | as above | as above |
| [Keras 3](https://forebay.readthedocs.io/en/latest/guides/trainers/#keras-3) | a generator for `fit` | a callback at an epoch's end | one process |
| [JAX and Flax](https://forebay.readthedocs.io/en/latest/guides/trainers/#jax-and-flax) | your loop; one global `jax.Array` per step | your checkpoint, with `pipe.state_dict()` | `jax.distributed` |

## PyTorch Lightning

The pipelines are built in the DataModule's `setup`, where the trainer's rank and device are known. A
`forebay.Epochs` wraps each one: one epoch per pass, batch dicts, and the epoch and position as state. Lightning
calls `state_dict` when it saves a checkpoint and `load_state_dict` when it resumes.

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
files = sorted(os.path.abspath(f) for f in glob.glob("data/images/*/*.jpg"))
if not os.path.exists("data/lt_train/_forebay"):
    forebay.index.files(
        "data/lt_train",
        [f for i, f in enumerate(files) if i % 8],
        path=forebay.index.PARENT,
    )
    forebay.index.files(
        "data/lt_val",
        [f for i, f in enumerate(files) if i % 8 == 0],
        path=forebay.index.PARENT,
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
            forebay.Pipeline(train)
            .image()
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
            forebay.Pipeline(val)
            .image()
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
# Again from the checkpoint at optimizer step 5 (batch 10 of this rank): the
# same rows from there on. (reruns add -v1, -v2, ...)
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

`python trainer_lightning.py` trains on one GPU, `--devices 4` on four, and `--devices 2 --cpu` on two CPU
processes:

```text
rank 0: 18 batches of 32, val acc 0.50
rank 0: resumed after batch 9, the same rows as the first run: True
world size 1: no row is in two ranks' shares of a step: True
```

`max_steps` counts optimizer steps. With `accumulate_grad_batches=2` and 7 batches an epoch, Lightning also
steps at each epoch's odd last batch, so optimizer step 5 comes after batch 9.

## Lightning Fabric

The loop is yours, so the pipeline needs no wrapper: the loop iterates it, and the checkpoint holds its
`state_dict()`. Put the state dict in the checkpoint, not the pipeline itself: `fabric.save` rebuilds
dataclasses, and a `Pipeline` is a frozen one.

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

files = sorted(os.path.abspath(f) for f in glob.glob("data/images/*/*.jpg"))
if not os.path.exists(
    "data/fa_train/_forebay"
):  # (once: fabric.launch() runs this script again per rank)
    forebay.index.files("data/fa_train", files, path=forebay.index.PARENT)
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
        forebay.Pipeline(plan)
        .image()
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
```

```text
rank 0: 20 batches of 32; resumed at batch 10, same rows: True
world size 1: no row is in two ranks' shares of a step: True
```

## Hugging Face Accelerate

`accelerator.prepare` takes the model and the optimizer. `accelerator.register_for_checkpointing(pipe)`
puts the pipeline's position into every `save_state` and restores it in `load_state`. An `Accelerator`
keeps every object registered with it, so resume in a new process, as a real resume is:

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
files = sorted(os.path.abspath(f) for f in glob.glob("data/images/*/*.jpg"))
with (
    accelerator.main_process_first()
):  # (indexed once, by the main process, before the others read it)
    if not os.path.exists("data/ac_train/_forebay"):
        forebay.index.files("data/ac_train", files, path=forebay.index.PARENT)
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
        forebay.Pipeline(plan)
        .image()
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
    for _, batch in pipe:  # (endless: epochs follow one another)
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
    # (every process's rows, stacked)
    everyone = accelerator.gather(torch.as_tensor(np.stack(rows)))
    if accelerator.is_main_process:
        steps = (
            everyone.reshape(accelerator.num_processes, len(rows), -1)
            .permute(1, 0, 2)
            .flatten(1)
        )
        disjoint = all(len(s.unique()) == len(s) for s in steps)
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
```

```text
$ python trainer_accelerate.py
rank 0: 20 batches of 32, state saved at optimizer step 5 (batch 10)
world size 1: no row is in two ranks' shares of a step: True
$ python trainer_accelerate.py --resume ckpt-accelerate/step5
rank 0: resumed at batch 10, the same rows as the first run: True
```

Several GPUs: `accelerate launch --multi_gpu --num_processes 4 trainer_accelerate.py`, or `torchrun`.

## Transformers `Trainer`

A `Trainer` subclass returns the pipelines from `get_train_dataloader` and `get_eval_dataloader`, and
computes the loss from forebay's batch dict. On resume, the pipeline continues from its saved step, so the
Trainer must not read and discard the epoch's batches up to the checkpoint:

- Transformers 5 counts the batches already trained and asks `get_resumed_dataloader` for a loader that
  skips them. The subclass returns the pipeline as it is, already at that batch, after checking that the
  two counts agree. The Trainer's own count of the epoch's batches then stays right, which decides where each
  gradient accumulation step ends.
- Transformers 4 has no such method. There, `ignore_data_skip=True` tells the Trainer there is nothing to skip.

The example sets `ignore_data_skip` for whichever version is installed. Two more `TrainingArguments` matter:

- `label_names=["label"]`, forebay's key, so evaluation goes through `compute_loss`.
- `eval_dataset` must be set for evaluation during training. The pipeline serves as one.

A callback saves the position next to each checkpoint and restores it when training begins. The Trainer
measures the epoch's length before that, so it plans with the whole epoch. `Epochs.set_epoch` follows the
Trainer's epochs, and after a resume its length is the steps left in that epoch.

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
files = sorted(os.path.abspath(f) for f in glob.glob("data/images/*/*.jpg"))
# (indexed once, by the main process, before the others read it)
with targs.main_process_first():
    if not os.path.exists("data/hf_train/_forebay"):
        forebay.index.files(
            "data/hf_train",
            [f for i, f in enumerate(files) if i % 8],
            path=forebay.index.PARENT,
        )
        forebay.index.files(
            "data/hf_val",
            [f for i, f in enumerate(files) if i % 8 == 0],
            path=forebay.index.PARENT,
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
    return forebay.Pipeline(plan).image().transform(*ops).to_torch(targs.device)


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
            pipe.state_dict()["step"] - pipe.epoch_bounds(dataloader.epoch)[0]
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
    # (every process's rows)
    everyone = trainer.accelerator.gather(
        torch.as_tensor(rows, device=targs.device)
    )
    if trainer.is_world_process_zero():
        steps = (
            everyone.reshape(targs.world_size, len(rows), -1)
            .permute(1, 0, 2)
            .flatten(1)
        )
        disjoint = all(len(s.unique()) == len(s) for s in steps)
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
```

```text
$ python trainer_transformers.py
rank 0: 18 batches of 32, eval loss 1.11, checkpoint at step 5
world size 1: no row is in two ranks' shares of a step: True
$ python trainer_transformers.py --resume ckpt-hf/checkpoint-5
rank 0: resumed after batch 9, the same rows as the first run: True
```

Several GPUs: `torchrun --nproc_per_node 4 trainer_transformers.py`.

## Causal language models

A token pipeline's `batch["tokens"]` is `(B, seq_len + 1)` and not shifted: the inputs are `tokens[:, :-1]` and the
next-token targets `tokens[:, 1:]` ([Language models](https://forebay.readthedocs.io/en/latest/guides/language-models/#windows)). `batch["loss_mask"]` is aligned
with the targets, and `position_ids` and `cu_seqlens` with the inputs. A Hugging Face causal LM
(`AutoModelForCausalLM`) shifts the `labels` it is given by one before its loss, so forebay's targets need care:

| Call | What the model trains on |
|---|---|
| `input_ids=tokens[:, :-1], labels=tokens[:, 1:]` | the token two ahead: the targets are shifted twice |
| `input_ids=tokens[:, :-1], labels=tokens[:, :-1]` | the next token, but each sample's last target is dropped |
| `input_ids=tokens[:, :-1], labels=targets, shift_labels=targets` | the next token, every target: `shift_labels` tells the model they are shifted already |

`targets` is `tokens[:, 1:]` with -100 where `loss_mask` is 0. `shift_labels` reaches the loss of the models
whose `forward` passes its extra arguments on to their loss (Llama, Qwen, Mistral and most others in Transformers
4.57 and 5); read the installed model's `forward` before relying on it. `labels` is still needed, since the model
computes a loss only when it is given.

Packed documents (`DocumentPacking`) attend only within themselves when the model reads the documents from
`position_ids`. Transformers' SDPA and eager attention do so only when the call has no attention mask and no cache,
so pass `use_cache=False`. FlashAttention's variable-length kernels take `cu_seqlens` instead.

The three scripts below train a small Llama, built from a config so that nothing is downloaded, on packed prompt
and response records (`make_toy_lm.py`, which writes `data/lm-tok` and its tokenizer). Each checks its loss
against an explicit cross-entropy of the same targets.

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
forebay.index.tokenize(
    "data/lm-tok",
    "data/lm.jsonl",
    tokenizer,
    column="response",
    prompt="prompt",
    eos=1,
)
```

### A plain loop

The loss the model computes from `labels` and `shift_labels` equals the masked cross-entropy of the targets. The
script also checks that the packed documents train as they would apart: the summed loss of a packed batch equals
the summed loss of its documents run one at a time.

```python
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, LlamaConfig

import forebay

# data/lm-tok: packed prompt / response records, from make_toy_lm.py.
dataset = forebay.Dataset("data/lm-tok")
plan = forebay.Plan(dataset, global_batch_size=8, seed=0)
pipe = (
    forebay.Pipeline(plan)
    .tokens(
        seq_len=32,
        packing=forebay.DocumentPacking(pad_id=0),
        loss_mask=True,
        documents=forebay.Documents(position_ids=True),
    )
    .to_torch("cuda")
)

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
        position_ids=batch[
            "position_ids"
        ].long(),  # (packed documents attend only within themselves)
        labels=labels,
        shift_labels=labels,
        # (with a cache, the model ignores the documents in position_ids)
        use_cache=False,
    )
    return out.loss, out.logits


step, batch = next(iter(pipe))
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

```text
loss 2.4985 = explicit cross-entropy 2.4985
summed loss of the packed documents: 209.878, the same as apart
loss after 100 steps: 0.045
```

### The Transformers `Trainer`

A `.map` stage adds the keys the `Trainer` reads: `input_ids`, and `labels`, the targets with -100 where no loss
counts. The `Trainer` counts the `labels` that are not -100 in each optimizer step, over its micro-batches and
ranks, as `num_items_in_batch`, and divides the summed loss by that count. A batch without `labels` loses this, and
gradient accumulation then weights the micro-batches unequally. `compute_loss` hands the model its own keys only,
with `shift_labels` and `use_cache=False`, and leaves the normalisation to the `Trainer`. The rest is as in
[Transformers `Trainer`](https://forebay.readthedocs.io/en/latest/guides/trainers/#transformers-trainer): `forebay.Epochs(..., length=forebay.EpochLength.LEFT)`, the
callback that keeps the pipeline's position in each checkpoint, and `ignore_data_skip` or
`get_resumed_dataloader`.

The script trains four optimizer steps of two micro-batches each, then trains the same batches in a plain loop
with the explicit loss and checks that both give the same weights. It then resumes from the checkpoint at step 2
and checks that the resumed run ends with the same weights again.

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
    )  # fmt: skip
    return (
        forebay.Pipeline(plan)
        .tokens(
            seq_len=32,
            packing=forebay.DocumentPacking(pad_id=0),
            loss_mask=True,
            documents=forebay.Documents(position_ids=True),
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

```text
Trainer and the explicit loss trained the same weights
resumed from step 2: the same weights as the run that was not interrupted
```

### TRL's `SFTTrainer`

`SFTTrainer` is a `Trainer` subclass, and the same keys serve it. Three settings differ:

- `SFTConfig(dataset_kwargs={"skip_prepare_dataset": True})` turns off TRL's tokenizing and packing, which forebay
  does. `SFTTrainer` still requires a `train_dataset`, so a one-row placeholder stands in.
- TRL's loss reads `labels` and accepts already shifted targets as `shift_labels`, which it scores without shifting.
  It divides the summed loss by `num_items_in_batch`, as the `Trainer` does.
- `SFTConfig` trains in bfloat16 by default; the script sets `bf16=False` to compare with a float32 reference.

TRL's GPU loss kernel needs compute capability 8.0 or higher, so on an older GPU the script trains on the CPU.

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
    )  # fmt: skip
    return (
        forebay.Pipeline(plan)
        .tokens(
            seq_len=32,
            packing=forebay.DocumentPacking(pad_id=0),
            loss_mask=True,
            documents=forebay.Documents(position_ids=True),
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

```text
SFTTrainer and the explicit loss trained the same weights
```

## Keras 3

With the PyTorch backend, forebay's tensors are Keras's tensors. `fit` takes a generator, with
`steps_per_epoch` equal to forebay's epoch length. `fit` resumes only at an epoch's start
(`initial_epoch`), so the pipeline's position is saved at an epoch's end.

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

files = sorted(os.path.abspath(f) for f in glob.glob("data/images/*/*.jpg"))
if not os.path.exists("data/ks_train/_forebay"):
    forebay.index.files(
        "data/ks_train",
        [f for i, f in enumerate(files) if i % 8],
        path=forebay.index.PARENT,
    )
    forebay.index.files(
        "data/ks_val",
        [f for i, f in enumerate(files) if i % 8 == 0],
        path=forebay.index.PARENT,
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
    return forebay.Pipeline(plan).image().transform(*ops).to_torch(device)


def batches(
    pipe: forebay.Pipeline, rows: list[np.ndarray]
) -> Iterator[tuple[Any, Any]]:
    """The pipeline as Keras's data: `(images, labels)`, NHWC as Keras's layers
    take them, epoch after epoch (an epoch of fit() is `pipe.steps_per_epoch()`
    of them)."""
    for _, b in pipe:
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
steps, rows = train_pipe.steps_per_epoch(0), []
m = model()
hist = m.fit(
    batches(train_pipe, rows),
    epochs=3,
    steps_per_epoch=steps,
    verbose=0,
    shuffle=False,  # (forebay shuffles)
    validation_data=evaluation(val_pipe),
    validation_steps=val_pipe.steps_per_epoch(0),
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

```text
21 batches of 32, val accuracy 0.88
resumed after epoch 0: 14 more batches, the same rows as the first run: True
```

## JAX and Flax

`to_jax(device)` delivers each process's share of the global batch on its device, and
`jax.make_array_from_process_local_data` joins the shares into one global `jax.Array`, sharded over the
mesh's `data` axis. The mesh's axes are `Auto`: with explicit sharding, JAX cannot tell how a weight's
gradient, summed over the sharded batch, should be sharded. The checkpoint here is the model and optimizer
state as host arrays with `pipe.state_dict()`; with Orbax, save the pipeline's state dict next to the
arrays.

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

files = sorted(os.path.abspath(f) for f in glob.glob("data/images/*/*.jpg"))
if jax.process_index() == 0 and not os.path.exists("data/jx_train/_forebay"):
    forebay.index.files("data/jx_train", files, path=forebay.index.PARENT)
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
    pipe = forebay.Pipeline(plan).image()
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
```

```text
process 0: 20 batches of 32; resumed after batch 10, same rows: True
world size 1: no row is in two ranks' shares of a step: True
```

On several hosts, run the script on each with `--processes N --process-id i`, and the first host's address
in `jax.distributed.initialize`.

## How these are checked

The documentation's tests run each script as shown. `python/tests/test_trainers.py` runs them as several
CPU processes: two Lightning and Fabric ranks, two Accelerate, `Trainer` and JAX processes, and Keras on
the CPU. It checks that the ranks share no row within a step and that each resumed run trains on the rows
of the uninterrupted one. The `Trainer` resume is checked in one process: the `Trainer` saves the optimizer
state of CPU processes on the device `cpu:0`, which `torch.load` cannot load back. The causal language model
scripts run in one process and check the weights they train against a plain loop with an explicit cross-entropy. The versions checked are
PyTorch 2.14.1, Lightning 2.6.6, Accelerate 1.16.0, Transformers 4.57.6, TRL 1.20.0, Keras 3.16.0, JAX 0.12.1, Flax
0.12.12 and Optax 0.2.9.
