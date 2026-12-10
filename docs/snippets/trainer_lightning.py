import argparse
import glob
import os
from collections.abc import Iterator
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


class Batches:
    """A forebay pipeline as a trainer's iterable: one epoch per pass, batch dicts, and its position as state.

    Lightning saves `state_dict()` in its checkpoints and calls `load_state_dict()` on resume, so a resumed run
    continues from the step it saved, with the same samples and augmentations."""

    def __init__(self, pipe: forebay.Pipeline, epochs: bool = True) -> None:
        self.pipe, self.epochs, self.epoch = pipe, epochs, 0

    def __len__(self) -> int:
        return self.pipe.steps_per_epoch(self.epoch)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for _, batch in self.pipe.epoch(self.epoch):
            yield batch
        if self.epochs:  # (an evaluation set passes over epoch 0 every time)
            self.epoch += 1

    def state_dict(self) -> dict[str, Any]:
        return {"epoch": self.epoch, "pipe": self.pipe.state_dict()}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.epoch = state["epoch"]
        self.pipe.load_state_dict(state["pipe"])


class Images(L.LightningDataModule):
    def setup(self, stage: str) -> None:
        # The plan's rank is Lightning's: forebay gives each rank its share of every global batch.
        rank = (self.trainer.world_size, self.trainer.global_rank)
        device = str(self.trainer.strategy.root_device)
        train = forebay.Plan(forebay.Dataset("data/lt_train"), batch=32, seed=0, rank=rank)
        self.train = Batches(
            forebay.Pipeline(train)
            .image()
            .transform(forebay.RandomResizedCrop(64), forebay.HFlip(), forebay.Normalize(*STATS))
            .to_torch(device)
        )
        val = forebay.Plan(
            forebay.Dataset("data/lt_val"),
            batch=16,
            seed=0,
            rank=rank,
            shuffle=forebay.Shuffle.NONE,
            last=forebay.Last.PARTIAL,
        )
        self.val = Batches(
            forebay.Pipeline(val)
            .image()
            .transform(forebay.Resize(73), forebay.CenterCrop(64), forebay.Normalize(*STATS))
            .to_torch(device, max_failures=0),
            epochs=False,
        )

    def train_dataloader(self) -> Batches:
        return self.train

    def val_dataloader(self) -> Batches:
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
