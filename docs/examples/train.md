# A complete training loop

This script trains a small CNN on the toy images, end to end. It has a training pipeline with augmentation
and normalisation, an evaluation pipeline, mixed precision and a few epochs. It takes a checkpoint in the
middle of an epoch, resumes from it, and prints the loader's own report at the end. It runs on a GPU, or on
the CPU when there is none, choosing the device from `torch.cuda.is_available()`, and it takes seconds. The
data is the toy images from [Your first pipeline](../getting-started/first-pipeline.md): 256 JPEGs of four
classes. Every eighth image is held out for evaluation, and both sets are indexed in place.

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

The rates and times differ on every run. The losses, accuracies and rows did not change across repeated
runs here. On the CPU path, with `CUDA_VISIBLE_DEVICES=` and bfloat16 autocast, the losses agree to 0.001 and
the accuracies to within a few of the 32 held-out images.

## What it shows

**Two pipelines, two plans.** The training plan is shuffled and endless. It has no epoch boundary, so
the loop is `for step, batch in train`, and an epoch is `len(train)` steps: 7 here, for 224 images in
batches of 32. The image lane does the random resized crop to an output size of 64 and the flip while decoding, and
`ColorJitter` and `Normalize` run as GPU (or CPU) stages. The evaluation plan does not shuffle, and its
image lane resizes and then takes a centre crop. It reads the same images in the same order each time, and
`val.epoch(0)` iterates exactly one pass and stops ([Dataset, Plan, Pipeline](../concepts/model.md#epochs)).
Its last step is partial, so that pass holds every held-out image exactly once whatever the batch size: the
32 images come in batches of 24 and 8. The training plan keeps the default, which fills every step and
completes an epoch's last step from the next epoch.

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
uninterrupted run ([Exact resume](../concepts/model.md#exact-resume)).

**Explain.** After the run, `train.explain()` says whether the loop waited on the loader. Here it did not,
so the verdict is `training-bound` and there is nothing to change. On real data with a real model, the same
call reports what to do ([Explain and check](../concepts/explain.md)).

## The same loop under `torchrun` (DDP)

forebay has no distributed runtime. Each rank builds the same plan with its own rank and world size, and
reads its slice of every global batch. Nothing is communicated between ranks. The loop changes in four
places: the plan's rank, the device, the model wrapper, and evaluation, where the counts are summed because
each rank sees a slice. This loop is not run here. [Multi-GPU](../guides/multi-gpu.md) has the CPU-side
layout checks.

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

- **Resume** reads the same state on every rank. The saved position belongs to rank 0's slice. A rank
  whose layout differs from the saved one resumes from the saved step alone, which is the same point in the
  same global sequence ([Exact resume](../concepts/model.md#exact-resume)). The same checkpoint therefore
  resumes on a different number of GPUs.
- **With model, tensor or pipeline parallelism**, the `DeviceMesh` has dimensions other than data. Ranks
  that differ only along those dimensions must read the same data.
  [`forebay.data_parallel`][forebay.data_parallel] returns the layout along the data dimensions, to pass to
  the plan as its rank: `size, rank = forebay.data_parallel(mesh, ["dp"])`, then `rank=(size, rank)`.
- **Every rank runs the same number of steps**, so collectives never wait for a rank that ran out of data.
  In training, with `forebay.Last.WRAP`, every step is full. In the evaluation pass, with
  `forebay.Last.PARTIAL`, the last step's items go to the first ranks. A rank can then get an empty batch,
  for which `n` adds 0. That is why the counts are summed with `all_reduce` rather than averaged. If your
  model cannot take an empty batch, skip the forward pass for it.
- **One process, several GPUs**, as in a notebook or `DataParallel`-style code, works too.
  `to_torch([0, 1, ...])` makes one lane per device, and each batch is a list of per-device batches.
