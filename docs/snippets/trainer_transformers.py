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
