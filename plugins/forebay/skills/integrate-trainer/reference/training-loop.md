# A plain PyTorch loop, and the same loop under torchrun

Extracted from "A complete training loop" (https://forebay.readthedocs.io/en/latest/examples/train/) by `build_references.py`, with the example script written out in full (in forebay's repository: `docs/snippets/train_loop.py`, run by the test suite; the DDP section is not run). The online page is the current version.

This script trains a small CNN on the toy images, end to end. It has a training pipeline with augmentation
and normalisation, an evaluation pipeline, mixed precision and a few epochs. It takes a checkpoint in the
middle of an epoch, resumes from it, and prints the loader's own report at the end. It runs on a GPU, or on
the CPU when there is none, choosing the device from `torch.cuda.is_available()`, and it takes seconds. The
data is the toy images from [Your first pipeline](https://forebay.readthedocs.io/en/latest/getting-started/first-pipeline/): 256 JPEGs of four
classes. Every eighth image is held out for evaluation, and both sets are indexed in place.

```python
import glob
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

import forebay

device = "cuda:0" if torch.cuda.is_available() else "cpu"
amp_dtype = torch.float16 if device != "cpu" else torch.bfloat16
torch.manual_seed(0)

# --- data: every 8th toy image is held out, and both sets are indexed in place
# The paths are absolute: relative ones would resolve against the dataset.
files = sorted(os.path.abspath(f) for f in glob.glob("data/images/*/*.jpg"))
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
    for step, batch in train:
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
            print("checkpoint:", train.state_dict())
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
train.explain()
```

```text
device cuda:0, autocast torch.float16
epoch 0: step 6 loss 0.674 val acc 0.59
checkpoint: {'step': 10, 'ranks': 1, 'rank': 0, 'format': 2, 'plan': 'cc4e6510f98c0c47', 'plan_fields': {'format': '2', 'dataset': '224 rows, keys 9b581321165aa4c962fd329468d29130', 'global_batch_size': '32', 'seed': '0', 'shuffle': '"Shuffle.GLOBAL"', 'units': '{"class":"Rows","crop":null,"jitter":[0.0,0.0],"within":null}', 'batching': 'null', 'weights': 'null', 'window': 'null', 'rule': 'null', 'where': 'null', 'rows': 'null', 'epoch_size': 'null', 'last': '"Last.WRAP"', 'order': 'null', 'draws': '"Draws.PER_USE"'}, 'data': 'c681c5311eb9c3bc'}
epoch 1: step 13 loss 0.628 val acc 0.75
epoch 2: step 20 loss 0.778 val acc 0.84
again, from the checkpoint:
resumed at step 10 (epoch 1)
epoch 1: step 13 loss 0.628 val acc 0.75
epoch 2: step 20 loss 0.778 val acc 0.84
steps 10..20 saw the same rows: True
--- explain
forebay explain
===============
delivered: 640 images in 2.3 s = 282.3/s; the training loop waited 0% of the time for batches
decode: 1056 images (0 PNG, 0 FBZC, 1056 JPEG), 0.01 MB each; 12 decode threads 1% busy
verdict: training-bound: the loader keeps up
stages on the engine's thread, ahead of the loop: Augment 0.65 ms per batch
ceiling: not measured; pipe.ceiling(train_step) measures the IO-free limit (one cached batch repeated), so speedups can be capped where they stop paying
tuning: Tuning(defaults) (engine defaults)
first batch after 0.1 s (planning, engine start-up; excluded above)

Nothing to change: the loader is not the bottleneck and reads what it needs.
```

The rates and times differ on every run. The losses, accuracies and rows did not change across repeated
runs here. On the CPU path, with `CUDA_VISIBLE_DEVICES=` and bfloat16 autocast, the losses agree to 0.001 and
the accuracies to within a few of the 32 held-out images.

## What it shows

**Two pipelines, two plans.** The training plan is shuffled and endless. It has no epoch boundary, so
the loop is `for step, batch in train`, and an epoch is `train.plan.steps(0)` steps: 7 here, for 224 images in
batches of 32. Its `forebay.Image` source does the random resized crop to an output size of 64 and the flip while decoding, and
`ColorJitter` and `Normalize` run as GPU (or CPU) stages. The evaluation plan does not shuffle, and its
pipeline resizes and then takes a centre crop. It reads the same images in the same order each time, and
`val.epoch(0)` iterates exactly one pass and stops ([Dataset, Plan, Pipeline](https://forebay.readthedocs.io/en/latest/concepts/model/#epochs)).
Its last step is partial, so that pass holds every held-out image exactly once whatever the batch size: the
32 images come in batches of 24 and 8. Evaluation uses `max_failures=0` so a skipped or replaced
sample raises an error before it can affect accuracy. See [unreadable samples](https://forebay.readthedocs.io/en/latest/concepts/model/#samples-that-cannot-be-read).
The training plan fills its last step with samples from the next epoch.

**The batch is ready on the device.** `batch["image"]` is a normalised `float32 [B, 3, H, W]` tensor and
`batch["label"]` an `int64 [B]` tensor, both on the device the pipeline was given. There is no `.to(device)`
and no `DataLoader`. Autocast covers the model's forward pass, and the pipeline's own output stays float32.

**Mixed precision.** On a GPU the loop uses fp16 autocast with a `GradScaler`. On the CPU it uses bf16
autocast with no scaler. The choice belongs to the loop, not to forebay. On GPUs that support bf16 (Ampere
and later), use it and drop the scaler.

**Resume in the middle of an epoch.** `train.state_dict()` returns the small dict printed at the
checkpoint. It holds the next step, this rank's position in its item stream, and the data-parallel layout.
It goes into the same file as the model and optimiser, and `load_state_dict` continues at that step. The
second run starts at step 10, in the middle of epoch 1, trains the same rows and arrives at the same losses.
The comparison on the last line is exact: the rows of steps 10 to 20 are identical to those of the
uninterrupted run ([Exact resume](https://forebay.readthedocs.io/en/latest/concepts/model/#exact-resume)).

**Explain.** After the run, `train.explain()` says whether the loop waited on the loader. Here it did not,
so the verdict is `training-bound` and there is nothing to change. On real data with a real model, the same
call reports what to do ([Explain and check](https://forebay.readthedocs.io/en/latest/concepts/explain/)).

## The same loop under `torchrun` (DDP)

Each process builds the same forebay plan, passes its world size and rank, and reads its slice of
each global batch. PyTorch synchronizes the model during training. During evaluation, sum the number
of correct predictions and the number of real samples across ranks to get global accuracy.
The [multi-GPU guide](https://forebay.readthedocs.io/en/latest/guides/multi-gpu/) shows how to inspect the split on the CPU.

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
