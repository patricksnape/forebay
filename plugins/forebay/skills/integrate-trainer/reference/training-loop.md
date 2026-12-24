# A plain PyTorch loop, and the same loop under torchrun

Extracted from "A complete training loop" (https://forebay.readthedocs.io/en/latest/examples/train/) by `build_references.py`, with the example script written out in full (in forebay's repository: `docs/snippets/train_loop.py`, run by the test suite; the DDP section is not run). The online page is the current version.

Train a small convolutional network on the 256 JPEGs from
[Read your first batch](https://forebay.readthedocs.io/en/latest/getting-started/first-pipeline/). After three epochs, restart from
a checkpoint partway through the second epoch and check that the model sees the same images
in the same order.

You need PyTorch and the `data/images` folder. The [complete script](https://forebay.readthedocs.io/en/latest/examples/train/#complete-script) runs
on a CUDA GPU if one is available and on the CPU otherwise. Run it from the directory that
contains `data/`. It creates two indexes and writes a checkpoint to `data/ckpt.pt`, replacing
any file there.

<a id="what-it-shows"></a>

## Split the images into training and validation sets

The script sorts the file paths and sets aside every eighth image for validation. That leaves
224 training images and 32 validation images. Both pipelines read from the same folder. Each
has its own plan so you can shuffle and crop the training images while keeping validation
repeatable.

### Train for seven steps per epoch

`train_pipe()` takes a random crop of each image, sometimes flips it and varies the brightness
and contrast. Each batch contains 32 images, so `train.plan.steps(0)` returns 7.

```python
STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
# (RESIZE: the evaluation short side before the centre crop)
BATCH, SIZE, RESIZE = 32, 64, 73


def train_pipe() -> forebay.Pipeline:
    # shuffled, endless
    plan = forebay.Plan(
        forebay.Dataset("data/train_ds"), global_batch_size=BATCH, seed=0
    )
    return (
        forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
        .transform(
            forebay.RandomResizedCrop(SIZE),
            forebay.HFlip(),
            forebay.ColorJitter(brightness=0.2, contrast=0.2),
            forebay.Normalize(*STATS),
        )
        .to_torch(device)
    )
```

The loop `for step, batch in train.steps()` continues across [epoch boundaries](https://forebay.readthedocs.io/en/latest/concepts/model/#epochs).
After every seven steps, it calls `evaluate`. After 21 steps, it stops.

`batch["image"]` is a normalised `float32` tensor of shape `(32, 3, 64, 64)` and
`batch["label"]` holds 32 `int64` labels. Both are on the model's device. PyTorch autocast
uses `float16` on the GPU with a gradient scaler, or `bfloat16` on the CPU without one.

### Count every validation image once

For validation, resize each image and take the centre crop. Use the same normalisation as
in training. Set `shuffle=forebay.Shuffle.NONE` to visit the images in storage order.

```python
def eval_pipe() -> forebay.Pipeline:
    # Every image once per pass: 32 images in batches of 24 and 8, as
    # Last.PARTIAL allows a smaller last batch.
    plan = forebay.Plan(
        forebay.Dataset("data/val_ds"),
        global_batch_size=24,
        seed=0,
        shuffle=forebay.Shuffle.NONE,
        last=forebay.Last.PARTIAL,
    )
    return (
        forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
        .transform(
            forebay.Resize(RESIZE),
            forebay.CenterCrop(SIZE),
            forebay.Normalize(*STATS),
        )
        .to_torch(device, max_failures=0)
    )
```

`val.epoch(0)` makes one pass over the validation set. With a batch size of 24, eight images
remain after the first batch. `Last.PARTIAL` returns those eight on their own. To compute
accuracy, divide the total number of correct predictions by 32. Averaging the two batch
accuracies would give the last eight images too much weight.

`max_failures=0` stops evaluation if [an image cannot be read](https://forebay.readthedocs.io/en/latest/concepts/model/#samples-that-cannot-be-read).

### Check the first step after a restart

After step 9, `fit` saves `train.state_dict()` alongside the model, optimiser and gradient
scaler. The pipeline state records the **next** step, 10. On restart, `train.load_state_dict`
restores that position before the loop asks for a batch.

```python
rows, train = fit(until=21, save_at=10)  # 3 epochs of 7 steps
print("again, from the checkpoint:")
resumed, _ = fit(until=21, resume="data/ckpt.pt")
same_rows = all(rows[s] == resumed[s] for s in range(10, 21))
assert same_rows
print("steps 10..20 saw the same rows:", same_rows)
```

The assertion compares the row numbers for every batch from step 10 through step 20 with
the uninterrupted run. This [checks the data order](https://forebay.readthedocs.io/en/latest/concepts/model/#exact-resume)
even when floating-point results vary between devices.

## Complete script

```python
import glob
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

import forebay

device = "cuda:0" if torch.cuda.is_available() else "cpu"
amp_dtype = torch.float16 if device != "cpu" else torch.bfloat16
torch.manual_seed(0)

# --- data: every 8th toy image is held out, and both sets are indexed in place
files = sorted(glob.glob("data/images/*/*.jpg"))
forebay.index.files(
    "data/train_ds",
    [f for i, f in enumerate(files) if i % 8],
    fields_from_path=forebay.index.PARENT,
)
forebay.index.files(
    "data/val_ds",
    [f for i, f in enumerate(files) if i % 8 == 0],
    fields_from_path=forebay.index.PARENT,
)

STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
# (RESIZE: the evaluation short side before the centre crop)
BATCH, SIZE, RESIZE = 32, 64, 73


def train_pipe() -> forebay.Pipeline:
    # shuffled, endless
    plan = forebay.Plan(
        forebay.Dataset("data/train_ds"), global_batch_size=BATCH, seed=0
    )
    return (
        forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
        .transform(
            forebay.RandomResizedCrop(SIZE),
            forebay.HFlip(),
            forebay.ColorJitter(brightness=0.2, contrast=0.2),
            forebay.Normalize(*STATS),
        )
        .to_torch(device)
    )




def eval_pipe() -> forebay.Pipeline:
    # Every image once per pass: 32 images in batches of 24 and 8, as
    # Last.PARTIAL allows a smaller last batch.
    plan = forebay.Plan(
        forebay.Dataset("data/val_ds"),
        global_batch_size=24,
        seed=0,
        shuffle=forebay.Shuffle.NONE,
        last=forebay.Last.PARTIAL,
    )
    return (
        forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
        .transform(
            forebay.Resize(RESIZE),
            forebay.CenterCrop(SIZE),
            forebay.Normalize(*STATS),
        )
        .to_torch(device, max_failures=0)
    )




def make_model() -> nn.Module:
    def block(i: int, o: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1),
            nn.BatchNorm2d(o),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

    return nn.Sequential(
        block(3, 16),
        block(16, 32),
        block(32, 64),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(64, 4),
    ).to(device)


@torch.no_grad()
def evaluate(model: nn.Module, val: forebay.Pipeline) -> float:
    model.eval()
    hit = n = 0
    for _, batch in val.epoch(0):  # exactly one pass over the set
        with torch.autocast(device.split(":")[0], dtype=amp_dtype):
            pred = model(batch["image"]).argmax(1)
        hit += (pred == batch["label"]).sum().item()
        n += len(pred)
    model.train()
    return hit / n


def fit(
    until: int, resume: str | None = None, save_at: int | None = None
) -> tuple[dict[int, Any], forebay.Pipeline]:
    """Train from the checkpoint `resume`, or from step 0, up to step `until`.

    Returns the rows of each step and the training pipeline.
    """
    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    # fp16 needs it, bf16 does not
    scaler = torch.amp.GradScaler("cuda", enabled=device != "cpu")
    train, val = train_pipe(), eval_pipe()
    steps_per_epoch = train.plan.steps(0)
    if resume:
        ck = torch.load(resume)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        # the data continues at the checkpoint's step
        train.load_state_dict(ck["data"])
        print(
            f"resumed at step {ck['data']['step']} (epoch {ck['data']['step'] // steps_per_epoch})"
        )
    rows = {}
    for step, batch in train.steps():
        with torch.autocast(device.split(":")[0], dtype=amp_dtype):
            loss = F.cross_entropy(model(batch["image"]), batch["label"])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        rows[step] = batch["row"].tolist()
        if (step + 1) % steps_per_epoch == 0:
            print(
                f"epoch {step // steps_per_epoch}: step {step} loss {loss.item():.3f} "
                f"val acc {evaluate(model, val):.2f}"
            )
        if step + 1 == save_at:  # a checkpoint in the middle of an epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                    "data": train.state_dict(),
                },
                "data/ckpt.pt",
            )
            print("checkpoint: next step", train.state_dict()["step"])
        if step + 1 == until:
            break
    return rows, train


print(f"device {device}, autocast {amp_dtype}")
rows, train = fit(until=21, save_at=10)  # 3 epochs of 7 steps
print("again, from the checkpoint:")
resumed, _ = fit(until=21, resume="data/ckpt.pt")
same_rows = all(rows[s] == resumed[s] for s in range(10, 21))
assert same_rows
print("steps 10..20 saw the same rows:", same_rows)
print("--- explain")
print(train.explain())
```

Look for these lines in the output.

```text
checkpoint: next step 10
...
resumed at step 10 (epoch 1)
...
steps 10..20 saw the same rows: True
```

The script also prints loss and validation accuracy after each epoch. At the end,
[`train.explain()`](https://forebay.readthedocs.io/en/latest/concepts/explain/) reports how much time the loop spent waiting
for batches. A `training-bound` verdict means the loader kept up with the model.

## The same loop under `torchrun` (DDP)

With `torchrun`, each process builds a plan with the same seed and global batch size.
The rank determines which slice of each batch it reads. With four GPUs and `BATCH = 32`,
each process trains on eight images per step.

This excerpt shows the parts of the script that change for distributed training. It uses
the constants, indexes and `make_model` from the complete script. The ellipsis stands for
the optimiser setup and training loop. During evaluation, sum the correct predictions and
the image counts across ranks before dividing. The [multi-GPU guide](https://forebay.readthedocs.io/en/latest/guides/multi-gpu/)
shows how to inspect the split on the CPU.

```python
# torchrun --nproc-per-node 4 train_ddp.py
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import forebay

dist.init_process_group("nccl")
size, rank, local = (
    dist.get_world_size(),
    dist.get_rank(),
    int(os.environ["LOCAL_RANK"]),
)
torch.cuda.set_device(local)

# BATCH is global (a multiple of the world size); each rank reads BATCH // size of every step.
train_plan = forebay.Plan(
    forebay.Dataset("data/train_ds"),
    global_batch_size=BATCH,
    seed=0,
    world_size=size,
    rank=rank,
)
val_plan = forebay.Plan(
    forebay.Dataset("data/val_ds"),
    global_batch_size=24,
    seed=0,
    shuffle=forebay.Shuffle.NONE,
    last=forebay.Last.PARTIAL,
    world_size=size,
    rank=rank,
)
train = (
    forebay.Pipeline(train_plan, forebay.Image(), forebay.Fields("label"))
    .transform(
        forebay.RandomResizedCrop(SIZE),
        forebay.HFlip(),
        forebay.ColorJitter(0.2, 0.2),
        forebay.Normalize(*STATS),
    )
    .to_torch(local)
)
val = (
    forebay.Pipeline(val_plan, forebay.Image(), forebay.Fields("label"))
    .transform(
        forebay.Resize(RESIZE),
        forebay.CenterCrop(SIZE),
        forebay.Normalize(*STATS),
    )
    .to_torch(local, max_failures=0)
)

model = DDP(make_model().cuda(local), device_ids=[local])
...
# Evaluate the CNN above. Each rank enters every DDP forward.
model.eval()
counts = torch.zeros(2, dtype=torch.int64, device=f"cuda:{local}")
with torch.no_grad():
    for _, batch in val.epoch(0):
        images, labels = batch["image"], batch["label"]
        n = len(labels)
        if n == 0:
            images = images.new_zeros((1, 3, SIZE, SIZE))
        pred = model(images).argmax(1)[:n]
        counts[0] += (pred == labels).sum()
        counts[1] += n
dist.all_reduce(counts)
accuracy = counts[0].item() / counts[1].item()
model.train()

# checkpoint on rank 0 only; every rank can load it (see below)
if rank == 0:
    torch.save(
        {
            "model": model.module.state_dict(),
            "opt": opt.state_dict(),
            "data": train.state_dict(),
        },
        "ckpt.pt",
    )
```

- **Resume** reads the same state on every rank. The saved position belongs to rank 0's slice. A rank
  whose layout differs from the saved one resumes from the saved step alone, which is the same point in the
  same global sequence ([Exact resume](https://forebay.readthedocs.io/en/latest/concepts/model/#exact-resume)). The same checkpoint therefore
  resumes on a different number of GPUs.
- **With model, tensor or pipeline parallelism**, the `DeviceMesh` has dimensions other than data. Ranks
  that differ only along those dimensions must read the same data.
  `forebay.data_parallel` returns the layout along the data dimensions, to pass to
  the plan as its rank: `size, rank = forebay.data_parallel(mesh, ["dp"])`, then `world_size=size, rank=rank`.
- **Partial evaluation batches.** The last step can give a rank zero images. DDP can synchronize model
  buffers during a forward pass, so every rank calls the wrapped model once per step. An empty rank
  passes one dummy image through this CNN in evaluation mode and discards its prediction. Each rank
  contributes only its real examples to the global counts.
- **One process, several GPUs**, as in a notebook or `DataParallel`-style code, works too.
  `to_torch([0, 1, ...])` makes one loader per device, and each batch is a list of per-device batches.
