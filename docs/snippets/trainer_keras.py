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
