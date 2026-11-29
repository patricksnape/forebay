# A complete training loop

A small CNN trained on the toy images, end to end: a training pipeline with augmentation and
normalisation, an evaluation pipeline, mixed precision, a few epochs, a checkpoint taken in the middle
of an epoch and resumed, and the loader's own report at the end. It runs on a GPU, and on the CPU when
there is none (the device is chosen from `torch.cuda.is_available()`); it takes seconds. The data comes from
[Your first pipeline](../getting-started/first-pipeline.md)'s toy images (256 JPEGs of four classes);
here every eighth image is held out for evaluation, and both sets are indexed in place.

```python
--8<-- "snippets/train_loop.py"
```

```text
device cuda:0, autocast torch.float16
epoch 0: step 6 loss 0.649 val acc 0.66
checkpoint: {'step': 10, 'position': 320, 'ranks': 1, 'rank': 0}
epoch 1: step 13 loss 0.543 val acc 0.84
epoch 2: step 20 loss 0.716 val acc 0.81
again, from the checkpoint:
resumed at step 10 (epoch 1)
epoch 1: step 13 loss 0.543 val acc 0.84
epoch 2: step 20 loss 0.716 val acc 0.81
steps 10..20 saw the same rows: True
--- explain
forebay explain
===============
delivered: 640 images in 0.7 s = 900.6/s; the training loop waited 1% of the time for batches
decode: 864 images (0 PNG, 0 FBZC, 864 JPEG), 0.01 MB each; 12 decode threads 2% busy
verdict: training-bound: the loader keeps up
map stages on the consumer's thread: Augment 0.18 ms per batch (of a 0.5 ms wait per batch)
ceiling: not measured; pipe.ceiling(train_step) measures the IO-free limit (one cached batch repeated), so speedups can be capped where they stop paying
tuning: Tuning(defaults) (lane defaults)
first batch after 0.1 s (planning, lane start-up; excluded above)

Nothing to change: the loader is not the bottleneck and reads what it needs.
```

The rates and times differ on every run; the losses, accuracies and rows did not in repeated runs here. On
the CPU path (`CUDA_VISIBLE_DEVICES=`, bfloat16 autocast) the losses agree to 0.001 and the accuracies to a
few of the 32 held-out images.

## What it shows

**Two pipelines, two plans.** The training plan is shuffled and endless:
`forebay.Plan(..., seed=0)` has no epoch boundary, so the loop is `for step, batch in train`, and an epoch is
`len(train)` steps (7 here: 224 images in batches of 32). `.image(size=64)` does the random-resized crop and
flip while decoding; `ColorJitter` and `Normalize` run as GPU (or CPU) stages. The evaluation plan uses
`shuffle=forebay.Shuffle.NONE` and `crop=forebay.Crop.CENTER` (resize, then centre crop), so it reads the same images
in the same order each time, and `val.epoch(0)` iterates exactly one pass and stops
([Dataset, Plan, Pipeline](../concepts/model.md#epochs)). Its `last=forebay.Last.PARTIAL` makes that pass every
held-out image exactly once whatever the batch: the 32 images come in batches of 24 and 8. (The training
plan keeps the default `forebay.Last.WRAP`: every step full, the last step of an epoch completed from the next.)

**The batch is ready on the device.** `batch["image"]` is a normalised `float32 [B, 3, H, W]` tensor and
`batch["label"]` an `int64 [B]`, on the device the pipeline was given. There is no `.to(device)` and no
`DataLoader`. Autocast covers the model's forward pass; the pipeline's own output stays float32.

**Mixed precision.** On a GPU: fp16 autocast with a `GradScaler`; on the CPU: bf16 autocast, no scaler. The
choice is the loop's, not forebay's. Use bf16 on GPUs that support it (Ampere and later) and drop the scaler.

**Resume in the middle of an epoch.** `train.state_dict()` is the small dict printed at the checkpoint (the next
step, this rank's position in its item stream, and the data-parallel layout). It goes into the same file as the
model and optimiser, and `load_state_dict` continues at that step: the second run starts at step 10, in the
middle of epoch 1, trains the same rows and arrives at the same losses. The comparison on the last line is
exact: the rows of steps 10 to 20 are identical to the uninterrupted run's.
([Exact resume](../concepts/model.md#exact-resume).)

**Explain.** `train.explain()` after the run says whether the loop waited on the loader. Here it did not (`training-bound`),
so there is nothing to change; on real data with a real model the same call reports what to do
([Explain and check](../concepts/explain.md)).

## The same loop under `torchrun` (DDP)

forebay has no distributed runtime: each rank builds the same plan with its own `rank=(size, rank)` and
reads its slice of every global batch, and nothing is communicated between ranks. The loop changes in four places:
the plan's rank, the device, wrapping the model, and evaluation (each rank sees a slice, so the counts are
summed). Not run here; the CPU-side layout checks are in [Multi-GPU](../guides/multi-gpu.md).

```python
# torchrun --nproc-per-node 4 train_ddp.py
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import forebay

dist.init_process_group("nccl")
size, rank, local = dist.get_world_size(), dist.get_rank(), int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local)

# BATCH is global (a multiple of the world size); each rank reads BATCH // size of every step.
train_plan = forebay.Plan(forebay.Dataset("data/train_ds"), batch=BATCH, seed=0, rank=(size, rank))
val_plan = forebay.Plan(forebay.Dataset("data/val_ds"), batch=24, seed=0, shuffle=forebay.Shuffle.NONE, last=forebay.Last.PARTIAL,
                   rank=(size, rank))
train = forebay.Pipeline(train_plan).image(size=SIZE).augment(forebay.ColorJitter(0.2, 0.2), forebay.Normalize(*STATS)).to_torch(local)
val = forebay.Pipeline(val_plan).image(size=SIZE, crop=forebay.Crop.CENTER).augment(forebay.Normalize(*STATS)).to_torch(local)

model = DDP(make_model().cuda(local), device_ids=[local])
...
# evaluation: every rank counts its slice, then the counts are summed
counts = torch.tensor([hit, n], device=f"cuda:{local}")
dist.all_reduce(counts)

# checkpoint on rank 0 only; every rank can load it (see below)
if rank == 0:
    torch.save({"model": model.module.state_dict(), "opt": opt.state_dict(), "data": train.state_dict()}, "ckpt.pt")
```

- **Resume** reads the same state on every rank. The saved position belongs to rank 0's slice, and a
  rank whose layout differs from the saved one resumes at the saved step only, which is the same point of
  the same global sequence ([Exact resume](../concepts/model.md#exact-resume)). The same checkpoint resumes on a
  different number of GPUs.
- **With model, tensor or pipeline parallelism** (a `DeviceMesh` with dimensions other than data), ranks that
  differ only along those dimensions must read the same data: `size, rank = forebay.data_parallel(mesh, ["dp"])`
  returns the layout along the data dimension(s), to pass as `rank=(size, rank)`
  ([`forebay.data_parallel`][forebay.data_parallel]).
- **Every rank runs the same number of steps**, so collectives never wait for a rank that ran out of data.
  In training (`forebay.Last.WRAP`) every step is full. In the `forebay.Last.PARTIAL` evaluation pass the last step's
  items go to the first ranks; a rank can get an empty batch (`n` then adds 0), which is why the counts are
  summed with `all_reduce` rather than averaged. Skip the forward pass for an empty batch if your model
  cannot take one.
- **One process, several GPUs** (a notebook, or `DataParallel`-style code): `to_torch([0, 1, ...])` makes one lane
  per device and each batch a list of per-device batches.
