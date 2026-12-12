# Training frameworks: the tested examples

Extracted from "Training frameworks" (https://forebay.readthedocs.io/en/latest/guides/trainers/) by `build_references.py`, with each example script written out in full (in forebay's repository: `docs/snippets/trainer_*.py`, run by `python/tests/test_trainers.py`). The online page is the current version. Each script trains on the docs' toy images and checks two things: no row is in two ranks' shares of a step, and a resumed run trains on the rows of the uninterrupted one. Use `help(...)` on the installed package for exact signatures.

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
    "--cpu", action="store_true", help="run on CPU processes (with --devices 2: two ranks)"
)
args = parser.parse_args()

# The toy images, every 8th held out. Indexed once: Lightning's DDP starts the other ranks by running this
# script again.
files = sorted(os.path.abspath(f) for f in glob.glob("data/images/*/*.jpg"))
if not os.path.exists("data/lt_train/_forebay"):
    forebay.index.files(
        "data/lt_train", [f for i, f in enumerate(files) if i % 8], path=forebay.index.PARENT
    )
    forebay.index.files(
        "data/lt_val", [f for i, f in enumerate(files) if i % 8 == 0], path=forebay.index.PARENT
    )
STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


class Images(L.LightningDataModule):
    def setup(self, stage: str) -> None:
        # The plan's rank is Lightning's: forebay gives each rank its share of every global batch.
        world_size, rank = self.trainer.world_size, self.trainer.global_rank
        device = str(self.trainer.strategy.root_device)
        train = forebay.Plan(
            forebay.Dataset("data/lt_train"),
            global_batch_size=32,
            seed=0,
            world_size=world_size,
            rank=rank,
        )
        # forebay.Epochs: one epoch per pass, batch dicts, and the epoch and position as checkpoint state
        # (Lightning saves state_dict() and calls load_state_dict() on resume).
        self.train = forebay.Epochs(
            forebay.Pipeline(train)
            .image()
            .transform(forebay.RandomResizedCrop(64), forebay.HFlip(), forebay.Normalize(*STATS))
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
            .transform(forebay.Resize(73), forebay.CenterCrop(64), forebay.Normalize(*STATS))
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
        accumulate_grad_batches=2,  # (max_steps counts optimizer steps: two batches each)
        use_distributed_sampler=False,  # forebay shards by the plan's rank; Lightning must not as well
        callbacks=[
            L.pytorch.callbacks.ModelCheckpoint("ckpt", every_n_train_steps=5, save_top_k=-1)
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
print(f"rank {rank}: {len(model.rows)} batches of {len(model.rows[0])}, val acc {acc:.2f}")
# Again from the checkpoint at optimizer step 5 (batch 10 of this rank): the same rows from there on.
step5 = max(glob.glob("ckpt/*step=5*.ckpt"), key=os.path.getmtime)  # (reruns add -v1, -v2, ...)
again, resumed = fit(10, resume=step5)
# (Optimizer steps of two batches, and one more at each epoch's odd last batch: compare the batches after the
# checkpoint.)
done = len(model.rows) - len(resumed.rows)
same = all(np.array_equal(a, b) for a, b in zip(model.rows[done:], resumed.rows, strict=True))
print(f"rank {rank}: resumed after batch {done}, the same rows as the first run: {same}")
trainer.strategy.barrier()
if rank == 0:
    every = [np.load(f"ckpt/rows-{r}.npy") for r in range(trainer.world_size)]
    disjoint = all(
        len(np.unique(np.concatenate(step))) == sum(map(len, step)) for step in zip(*every)
    )
    print(f"world size {len(every)}: no row is in two ranks' shares of a step: {disjoint}")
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
    "--cpu", action="store_true", help="run on CPU processes (with --devices 2: two ranks)"
)
args = parser.parse_args()

files = sorted(os.path.abspath(f) for f in glob.glob("data/images/*/*.jpg"))
if not os.path.exists(
    "data/fa_train/_forebay"
):  # (once: fabric.launch() runs this script again per rank)
    forebay.index.files("data/fa_train", files, path=forebay.index.PARENT)
STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
ACCUMULATE, STEPS = 2, 10

fabric = L.Fabric(accelerator="cpu" if args.cpu else "auto", devices=args.devices)
fabric.launch()


def pipeline() -> forebay.Pipeline:
    # The plan's rank is Fabric's: forebay gives each rank its share of every global batch, so the loop takes
    # the pipeline as it is (no fabric.setup_dataloaders, which is for torch DataLoaders).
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
        .transform(forebay.RandomResizedCrop(64), forebay.HFlip(), forebay.Normalize(*STATS))
        .to_torch(str(fabric.device))
    )


def train(resume: str | None = None) -> list[np.ndarray]:
    """Train STEPS optimizer steps (from a checkpoint's step, when given); returns the rows of every batch."""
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
        # The pipeline's position comes back among the entries `state` does not name (a Pipeline is a frozen
        # dataclass, which fabric.save would try to rebuild, so the checkpoint holds its state_dict()).
        rest = fabric.load(resume, state)
        pipe.load_state_dict(rest["pipe"])  # (the loop continues from the saved step)
    rows: list[np.ndarray] = []
    batches = iter(pipe)  # (endless: epochs follow one another)
    while state["step"] < STEPS:
        for k in range(ACCUMULATE):
            _, batch = next(batches)
            rows.append(np.asarray(batch["row"]))
            with fabric.no_backward_sync(model, enabled=k < ACCUMULATE - 1):
                loss = F.cross_entropy(model(batch["image"]), batch["label"]) / ACCUMULATE
                fabric.backward(loss)
        opt.step()
        opt.zero_grad()
        state["step"] += 1
        if state["step"] == 5:
            fabric.save("ckpt-fabric/step5.ckpt", {**state, "pipe": pipe.state_dict()})
    return rows


first = train()
resumed = train(resume="ckpt-fabric/step5.ckpt")
same = all(np.array_equal(a, b) for a, b in zip(first[10:], resumed, strict=True))
print(
    f"rank {fabric.global_rank}: {len(first)} batches of {len(first[0])}; resumed at batch 10, same rows: {same}"
)
mine = np.concatenate(first)
everyone = fabric.all_gather(torch.as_tensor(mine))  # (every rank's rows, stacked)
if fabric.global_rank == 0:
    steps = (
        everyone.reshape(fabric.world_size, len(first), -1).permute(1, 0, 2).reshape(len(first), -1)
    )
    print(
        f"world size {fabric.world_size}: no row is in two ranks' shares of a step: "
        f"{all(len(s.unique()) == len(s) for s in steps)}"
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
parser.add_argument("--resume", help="a state saved by an earlier run, to continue from")
args = (
    parser.parse_args()
)  # (ranks come from the launcher: accelerate launch --num_processes N ...)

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
    """Train to optimizer step STEPS (from a saved state's step, when given); returns the rows of every batch."""
    torch.manual_seed(0)
    net = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Linear(32, 4),
    )  # fmt: skip
    # The model and optimizer go through prepare(); the pipeline does not (prepare wraps torch DataLoaders, and
    # forebay already gives each process its share of every global batch, on its device).
    model, opt = accelerator.prepare(net, torch.optim.AdamW(net.parameters(), lr=3e-3))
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
        .transform(forebay.RandomResizedCrop(64), forebay.HFlip(), forebay.Normalize(*STATS))
        .to_torch(str(accelerator.device))
    )
    # save_state() / load_state() keep the pipeline's position with the weights (it has state_dict and
    # load_state_dict).
    accelerator.register_for_checkpointing(pipe)
    step = 0
    if resume:
        accelerator.load_state(resume)
        step = 5
    rows: list[np.ndarray] = []
    for _, batch in pipe:  # (endless: epochs follow one another)
        rows.append(np.asarray(batch["row"]))
        with accelerator.accumulate(model):
            accelerator.backward(F.cross_entropy(model(batch["image"]), batch["label"]))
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
    everyone = accelerator.gather(
        torch.as_tensor(np.stack(rows))
    )  # (every process's rows, stacked)
    if accelerator.is_main_process:
        steps = (
            everyone.reshape(accelerator.num_processes, len(rows), -1).permute(1, 0, 2).flatten(1)
        )
        print(
            f"world size {accelerator.num_processes}: no row is in two ranks' shares of a step: "
            f"{all(len(s.unique()) == len(s) for s in steps)}"
        )
else:
    first = np.load(f"ckpt-accelerate/rows-{rank}.npy")
    same = all(np.array_equal(a, b) for a, b in zip(first[10:], rows, strict=True))
    print(f"rank {rank}: resumed at batch 10, the same rows as the first run: {same}")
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
from transformers import PrinterCallback, Trainer, TrainerCallback, TrainingArguments

import forebay

parser = argparse.ArgumentParser()
parser.add_argument("--cpu", action="store_true")
parser.add_argument("--resume", help="a checkpoint folder of an earlier run, to continue from")
args = parser.parse_args()  # (ranks come from the launcher: torchrun --nproc_per_node N ...)

STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
targs = TrainingArguments(
    output_dir="ckpt-hf",
    max_steps=10,
    gradient_accumulation_steps=2,
    learning_rate=3e-3,
    save_steps=5,
    eval_strategy="steps",
    eval_steps=5,
    # (on resume the pipeline continues from its saved step, so nothing is skipped: Transformers 5 counts the batches
    # already trained and asks get_resumed_dataloader below for the rest; Transformers 4 is told there is nothing to skip)
    ignore_data_skip=not hasattr(Trainer, "get_resumed_dataloader"),
    label_names=["label"],  # (forebay's key: evaluation then goes through compute_loss)
    use_cpu=args.cpu,
    report_to=[],
    logging_strategy="no",
    disable_tqdm=True,
)
files = sorted(os.path.abspath(f) for f in glob.glob("data/images/*/*.jpg"))
with targs.main_process_first():  # (indexed once, by the main process, before the others read it)
    if not os.path.exists("data/hf_train/_forebay"):
        forebay.index.files(
            "data/hf_train", [f for i, f in enumerate(files) if i % 8], path=forebay.index.PARENT
        )
        forebay.index.files(
            "data/hf_val", [f for i, f in enumerate(files) if i % 8 == 0], path=forebay.index.PARENT
        )


def pipeline(dataset: str, train: bool) -> forebay.Pipeline:
    # The plan's rank is the Trainer's: forebay gives each process its share of every global batch.
    world_size, rank = targs.world_size, targs.process_index
    if train:
        plan = forebay.Plan(
            forebay.Dataset(dataset), global_batch_size=32, seed=0, world_size=world_size, rank=rank
        )
        ops = (forebay.RandomResizedCrop(64), forebay.HFlip(), forebay.Normalize(*STATS))
    else:
        plan = forebay.Plan(
            forebay.Dataset(dataset), global_batch_size=16, seed=0, world_size=world_size, rank=rank,
            shuffle=forebay.Shuffle.NONE, last=forebay.Last.PARTIAL,
        )  # fmt: skip
        ops = (forebay.Resize(73), forebay.CenterCrop(64), forebay.Normalize(*STATS))
    return forebay.Pipeline(plan).image().transform(*ops).to_torch(targs.device)


class ForebayTrainer(Trainer):
    """The Trainer with forebay's batches: the pipelines replace the datasets, samplers and DataLoaders."""

    def __init__(self, *a: Any, train: forebay.Epochs, val: forebay.Epochs, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.train_batches, self.val_batches, self.rows = train, val, []

    def get_train_dataloader(self) -> Any:
        return self.train_batches

    def get_eval_dataloader(self, eval_dataset: Any = None) -> Any:
        return self.val_batches

    def get_resumed_dataloader(self, dataloader: Any, num_batches: int) -> Any:
        # The Trainer resumes num_batches into the epoch; the pipeline is already there (PipelineState loaded it).
        pipe = dataloader.pipe
        done = pipe.state_dict()["step"] - pipe.epoch_bounds(dataloader.epoch)[0]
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
    """Keeps the pipeline's position in every checkpoint, and restores it when the Trainer resumes."""

    def __init__(self, batches: forebay.Epochs, resume: str | None) -> None:
        self.batches, self.resume = batches, resume

    def on_save(self, args: TrainingArguments, state: Any, control: Any, **kw: Any) -> None:
        if state.is_world_process_zero:
            torch.save(
                self.batches.state_dict(),
                f"{args.output_dir}/checkpoint-{state.global_step}/forebay.pt",
            )

    def on_train_begin(self, args: TrainingArguments, state: Any, control: Any, **kw: Any) -> None:
        if (
            self.resume
        ):  # (after the Trainer measured the epoch: the length it plans with is the full one)
            self.batches.load_state_dict(torch.load(f"{self.resume}/forebay.pt"))


torch.manual_seed(0)
model = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
    nn.Flatten(), nn.Linear(32, 4),
)  # fmt: skip
# forebay.Epochs is the dataloader: the epoch the Trainer sets (set_epoch), its length after a resume (LEFT: the
# steps left in that epoch, which is what the Trainer runs of it), batch dicts, and the epoch and position as state.
train, val = (
    forebay.Epochs(pipeline("data/hf_train", train=True), length=forebay.EpochLength.LEFT),
    forebay.Epochs(pipeline("data/hf_val", train=False), advance=False),
)
trainer = ForebayTrainer(
    model=model,
    args=targs,
    train=train,
    val=val,
    eval_dataset=val,  # (the Trainer wants one to evaluate every eval_steps; get_eval_dataloader returns it)
    callbacks=[PipelineState(train, args.resume)],
)
trainer.remove_callback(
    PrinterCallback
)  # (the Trainer's own log lines: this example prints its own)
trainer.train(resume_from_checkpoint=args.resume)
rows = np.stack(trainer.rows)
rank = targs.process_index
if not args.resume:
    np.save(f"ckpt-hf/rows-{rank}.npy", rows)
    loss = trainer.evaluate()["eval_loss"]
    print(
        f"rank {rank}: {len(rows)} batches of {rows.shape[1]}, eval loss {loss:.2f}, checkpoint at step 5"
    )
    everyone = trainer.accelerator.gather(
        torch.as_tensor(rows, device=targs.device)
    )  # (every process's rows)
    if trainer.is_world_process_zero():
        steps = everyone.reshape(targs.world_size, len(rows), -1).permute(1, 0, 2).flatten(1)
        print(
            f"world size {targs.world_size}: no row is in two ranks' shares of a step: "
            f"{all(len(s.unique()) == len(s) for s in steps)}"
        )
else:
    first = np.load(f"ckpt-hf/rows-{rank}.npy")
    done = len(first) - len(rows)
    print(
        f"rank {rank}: resumed after batch {done}, the same rows as the first run: {np.array_equal(first[done:], rows)}"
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

## Keras 3

With the PyTorch backend, forebay's tensors are Keras's tensors. `fit` takes a generator, with
`steps_per_epoch` equal to forebay's epoch length. `fit` resumes only at an epoch's start
(`initial_epoch`), so the pipeline's position is saved at an epoch's end.

```python
import glob
import os
from collections.abc import Iterator
from typing import Any

os.environ.setdefault(
    "KERAS_BACKEND", "torch"
)  # (Keras 3 on PyTorch: forebay's tensors are its tensors)

import keras
import numpy as np
import torch

import forebay

files = sorted(os.path.abspath(f) for f in glob.glob("data/images/*/*.jpg"))
if not os.path.exists("data/ks_train/_forebay"):
    forebay.index.files(
        "data/ks_train", [f for i, f in enumerate(files) if i % 8], path=forebay.index.PARENT
    )
    forebay.index.files(
        "data/ks_val", [f for i, f in enumerate(files) if i % 8 == 0], path=forebay.index.PARENT
    )
STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
device = "cuda:0" if torch.cuda.is_available() else "cpu"


def pipeline(dataset: str, train: bool) -> forebay.Pipeline:
    if train:
        plan = forebay.Plan(forebay.Dataset(dataset), global_batch_size=32, seed=0)
        ops = (forebay.RandomResizedCrop(64), forebay.HFlip(), forebay.Normalize(*STATS))
    else:
        plan = forebay.Plan(
            forebay.Dataset(dataset),
            global_batch_size=16,
            seed=0,
            shuffle=forebay.Shuffle.NONE,
            last=forebay.Last.PARTIAL,
        )
        ops = (forebay.Resize(73), forebay.CenterCrop(64), forebay.Normalize(*STATS))
    return forebay.Pipeline(plan).image().transform(*ops).to_torch(device)


def batches(pipe: forebay.Pipeline, rows: list[np.ndarray]) -> Iterator[tuple[Any, Any]]:
    """The pipeline as Keras's data: `(images, labels)`, NHWC as Keras's layers take them, epoch after epoch (an
    epoch of fit() is `pipe.steps_per_epoch()` of them)."""
    for _, b in pipe:
        rows.append(np.asarray(b["row"]))
        yield b["image"].permute(0, 2, 3, 1), b["label"]


def evaluation(pipe: forebay.Pipeline) -> Iterator[tuple[Any, Any]]:
    """The evaluation set, one pass per validation run (validation_steps of them)."""
    while True:
        for _, b in pipe.epoch(0):
            yield b["image"].permute(0, 2, 3, 1), b["label"]


class SaveAtEpochEnd(keras.callbacks.Callback):
    """Saves the model and the pipeline's position at the end of epoch `at`: fit() resumes at an epoch's start
    (initial_epoch), so that is where the pipeline's position is kept."""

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
        keras.layers.Conv2D(16, 3, padding="same", activation="relu"), keras.layers.MaxPooling2D(),
        keras.layers.Conv2D(32, 3, padding="same", activation="relu"), keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(4),
    ])  # fmt: skip
    m.compile(
        keras.optimizers.AdamW(3e-3),
        keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return m


train_pipe, val_pipe = pipeline("data/ks_train", True), pipeline("data/ks_val", False)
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
print(f"{len(rows)} batches of {len(rows[0])}, val accuracy {hist.history['val_accuracy'][-1]:.2f}")

# Resume after epoch 1: the saved model, and a new pipeline at the saved step; fit epochs 1 and 2 again.
again, more = pipeline("data/ks_train", True), []
again.load_state_dict(torch.load("ckpt-keras-epoch1.pt"))
m = keras.models.load_model("ckpt-keras-epoch1.keras")
m.fit(
    batches(again, more), epochs=3, initial_epoch=1, steps_per_epoch=steps, verbose=0, shuffle=False
)
same = all(np.array_equal(a, b) for a, b in zip(rows[steps:], more, strict=True))
print(f"resumed after epoch 0: {len(more)} more batches, the same rows as the first run: {same}")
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
if args.processes > 1:  # (one process per host; each one runs this script with its id)
    jax.distributed.initialize("localhost:12355", args.processes, args.process_id)

files = sorted(os.path.abspath(f) for f in glob.glob("data/images/*/*.jpg"))
if jax.process_index() == 0 and not os.path.exists("data/jx_train/_forebay"):
    forebay.index.files("data/jx_train", files, path=forebay.index.PARENT)
multihost_utils.sync_global_devices("indexed")  # (the others wait for process 0's index)
STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

# One global batch over every process's devices: forebay reads each process's share of it (the plan's rank is
# the process), and make_array_from_process_local_data puts the shares together into one jax.Array.
mesh = jax.make_mesh(
    (jax.device_count(),), ("data",), axis_types=(jax.sharding.AxisType.Auto,)
)  # (data parallel)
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
    pipe = pipe.transform(forebay.RandomResizedCrop(64), forebay.HFlip(), forebay.Normalize(*STATS))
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
def train_step(model: CNN, opt: nnx.Optimizer, x: jax.Array, y: jax.Array) -> jax.Array:
    def loss(m: CNN) -> jax.Array:
        return optax.softmax_cross_entropy_with_integer_labels(m(x), y).mean()

    value, grads = nnx.value_and_grad(loss)(model)
    opt.update(model, grads)
    return value


def train(resume: str | None = None, steps: int = 20) -> list[np.ndarray]:
    """Train `steps` batches (two per optimizer step), from a checkpoint when given; returns every batch's rows."""
    model = CNN(nnx.Rngs(0))
    opt = nnx.Optimizer(
        model, optax.MultiSteps(optax.adamw(3e-3), every_k_schedule=2), wrt=nnx.Param
    )
    pipe, done = pipeline(), 0
    if resume:
        with open(resume, "rb") as f:
            saved = pickle.load(f)
        nnx.update(model, saved["model"])
        nnx.update(opt, saved["opt"])
        pipe.load_state_dict(saved["pipe"])  # (the loop continues from the saved step)
        done = saved["batches"]
    rows = []
    for _, b in pipe:  # (endless: epochs follow one another)
        rows.append(np.asarray(b["row"]))
        image = jnp.transpose(jnp.asarray(b["image"]), (0, 2, 3, 1))  # (NHWC for nnx.Conv)
        x = jax.make_array_from_process_local_data(batch_sharding, image)
        y = jax.make_array_from_process_local_data(batch_sharding, jnp.asarray(b["label"]))
        train_step(model, opt, x, y)
        done += 1
        if done == 10 and jax.process_index() == 0:
            # The model and optimizer state as host arrays, and the pipeline's position, after batch 10.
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
same = all(np.array_equal(a, b) for a, b in zip(first[10:], resumed, strict=True))
print(
    f"process {jax.process_index()}: {len(first)} batches of {len(first[0])}; resumed after batch 10, "
    f"same rows: {same}"
)
everyone = multihost_utils.process_allgather(np.stack(first))  # (every process's rows)
if jax.process_index() == 0:
    steps = np.moveaxis(np.asarray(everyone).reshape(jax.process_count(), len(first), -1), 0, 1)
    print(
        f"world size {jax.process_count()}: no row is in two ranks' shares of a step: "
        f"{all(len(np.unique(s)) == s.size for s in steps)}"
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
state of CPU processes on the device `cpu:0`, which `torch.load` cannot load back. The versions checked are
PyTorch 2.14.1, Lightning 2.6.6, Accelerate 1.16.0, Transformers 4.57.6, Keras 3.16.0, JAX 0.12.1, Flax
0.12.12 and Optax 0.2.9.
