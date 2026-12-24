# A complete training loop

Train a small convolutional network on the 256 JPEGs from
[Read your first batch](../getting-started/first-pipeline.md). After three epochs, restart from
a checkpoint partway through the second epoch and check that the model sees the same images
in the same order.

You need PyTorch and the `data/images` folder. The [complete script](#complete-script) runs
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
--8<-- "snippets/train_loop.py:train"
```

The loop `for step, batch in train.steps()` continues across [epoch boundaries](../concepts/model.md#epochs).
After every seven steps, it calls `evaluate`. After 21 steps, it stops.

`batch["image"]` is a normalised `float32` tensor of shape `(32, 3, 64, 64)` and
`batch["label"]` holds 32 `int64` labels. Both are on the model's device. PyTorch autocast
uses `float16` on the GPU with a gradient scaler, or `bfloat16` on the CPU without one.

### Count every validation image once

For validation, resize each image and take the centre crop. Use the same normalisation as
in training. Set `shuffle=forebay.Shuffle.NONE` to visit the images in storage order.

```python
--8<-- "snippets/train_loop.py:validate"
```

`val.epoch(0)` makes one pass over the validation set. With a batch size of 24, eight images
remain after the first batch. `Last.PARTIAL` returns those eight on their own. To compute
accuracy, divide the total number of correct predictions by 32. Averaging the two batch
accuracies would give the last eight images too much weight.

`max_failures=0` stops evaluation if [an image cannot be read](../concepts/model.md#samples-that-cannot-be-read).

### Check the first step after a restart

After step 9, `fit` saves `train.state_dict()` alongside the model, optimiser and gradient
scaler. The pipeline state records the **next** step, 10. On restart, `train.load_state_dict`
restores that position before the loop asks for a batch.

```python
--8<-- "snippets/train_loop.py:restart"
```

The assertion compares the row numbers for every batch from step 10 through step 20 with
the uninterrupted run. This [checks the data order](../concepts/model.md#exact-resume)
even when floating-point results vary between devices.

## Complete script

```python
--8<-- "snippets/train_loop.py"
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
[`train.explain()`](../concepts/explain.md) reports how much time the loop spent waiting
for batches. A `training-bound` verdict means the loader kept up with the model.

## The same loop under `torchrun` (DDP)

With `torchrun`, each process builds a plan with the same seed and global batch size.
The rank determines which slice of each batch it reads. With four GPUs and `BATCH = 32`,
each process trains on eight images per step.

This excerpt shows the parts of the script that change for distributed training. It uses
the constants, indexes and `make_model` from the complete script. The ellipsis stands for
the optimiser setup and training loop. During evaluation, sum the correct predictions and
the image counts across ranks before dividing. The [multi-GPU guide](../guides/multi-gpu.md)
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
  same global sequence ([Exact resume](../concepts/model.md#exact-resume)). The same checkpoint therefore
  resumes on a different number of GPUs.
- **With model, tensor or pipeline parallelism**, the `DeviceMesh` has dimensions other than data. Ranks
  that differ only along those dimensions must read the same data.
  [`forebay.data_parallel`][forebay.data_parallel] returns the layout along the data dimensions, to pass to
  the plan as its rank: `size, rank = forebay.data_parallel(mesh, ["dp"])`, then `world_size=size, rank=rank`.
- **Partial evaluation batches.** The last step can give a rank zero images. DDP can synchronize model
  buffers during a forward pass, so every rank calls the wrapped model once per step. An empty rank
  passes one dummy image through this CNN in evaluation mode and discards its prediction. Each rank
  contributes only its real examples to the global counts.
- **One process, several GPUs**, as in a notebook or `DataParallel`-style code, works too.
  `to_torch([0, 1, ...])` makes one loader per device, and each batch is a list of per-device batches.
