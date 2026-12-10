import argparse
import glob
import os
from collections.abc import Iterator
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
    ignore_data_skip=True,  # (on resume the pipeline continues from its saved step: nothing to skip)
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


class Batches:
    """A forebay pipeline as the Trainer's dataloader: the epoch it sets, batch dicts, and its position as state.

    After `load_state_dict` its length is the steps left in the epoch it resumes, which is what the Trainer runs
    of that epoch."""

    def __init__(self, pipe: forebay.Pipeline) -> None:
        self.pipe, self.epoch, self.at = pipe, 0, None

    def set_epoch(self, epoch: int) -> None:  # (called by the Trainer before each epoch)
        self.epoch = epoch

    def __len__(self) -> int:
        first, end = self.pipe.epoch_bounds(self.epoch)
        return end - max(first, self.at or 0)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for _, batch in self.pipe.epoch(self.epoch):
            yield batch
        self.at = None

    def state_dict(self) -> dict[str, Any]:
        return self.pipe.state_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.pipe.load_state_dict(state)
        self.at = state["step"]


def pipeline(dataset: str, train: bool) -> forebay.Pipeline:
    # The plan's rank is the Trainer's: forebay gives each process its share of every global batch.
    rank = (targs.world_size, targs.process_index)
    if train:
        plan = forebay.Plan(forebay.Dataset(dataset), batch=32, seed=0, rank=rank)
        ops = (forebay.RandomResizedCrop(64), forebay.HFlip(), forebay.Normalize(*STATS))
    else:
        plan = forebay.Plan(
            forebay.Dataset(dataset), batch=16, seed=0, rank=rank,
            shuffle=forebay.Shuffle.NONE, last=forebay.Last.PARTIAL,
        )  # fmt: skip
        ops = (forebay.Resize(73), forebay.CenterCrop(64), forebay.Normalize(*STATS))
    return forebay.Pipeline(plan).image().transform(*ops).to_torch(targs.device)


class ForebayTrainer(Trainer):
    """The Trainer with forebay's batches: the pipelines replace the datasets, samplers and DataLoaders."""

    def __init__(self, *a: Any, train: Batches, val: Batches, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.train_batches, self.val_batches, self.rows = train, val, []

    def get_train_dataloader(self) -> Any:
        return self.train_batches

    def get_eval_dataloader(self, eval_dataset: Any = None) -> Any:
        return self.val_batches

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

    def __init__(self, batches: Batches, resume: str | None) -> None:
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
train, val = (
    Batches(pipeline("data/hf_train", train=True)),
    Batches(pipeline("data/hf_val", train=False)),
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
