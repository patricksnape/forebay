# Multi-GPU

forebay has no distributed runtime of its own. A [`Plan`][forebay.Plan] is a pure function of its
arguments, so data parallelism is arithmetic. Every rank builds the same plan, passing its own
`world_size=size, rank=rank`, and reads its contiguous `global_batch_size // world_size` slice of each global step. No process talks
to another, nothing is broadcast, and there is no shuffle buffer to keep in step.

## One process per GPU (torchrun)

```python
# torchrun --nproc-per-node 4 train.py
import os
import torch
import torch.distributed as dist
import forebay

dist.init_process_group("nccl")
size, rank, local = (
    dist.get_world_size(),
    dist.get_rank(),
    int(os.environ["LOCAL_RANK"]),
)
torch.cuda.set_device(local)

# 256 is global: 64 per rank
plan = forebay.Plan(
    forebay.Dataset("s3://bucket/train"),
    global_batch_size=256,
    seed=0,
    world_size=size,
    rank=rank,
)
pipe = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    .transform(
        forebay.RandomResizedCrop(224),
        forebay.HFlip(),
        forebay.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    )
    .to_torch(local)
)
for step, batch in pipe:
    ...  # batch["image"]: [64, 3, 224, 224] on this rank's GPU
```

The batch size given to `Plan` is the **global** batch. It must divide by the world size, and
otherwise [`Plan.local_batch_size`][forebay.Plan.local_batch_size] raises `ValueError`. Every rank runs the same
number of steps, so collectives never wait for a rank that ran out.

A plan without `world_size=` gives every process the same samples. A loop started that way in a `torch.distributed`
group of several processes warns; pass `world_size=1` if the processes are meant to share their samples.

### Cores per rank

Every rank decodes on the CPU, so the ranks of a machine share its cores. A data-parallel GPU pipeline takes the
cores it detects divided by the GPUs it sees: under torchrun every rank sees every GPU of its node, so 8 ranks on
a 32-core, 8-GPU node take 4 decode threads each. A rank that sees only its own GPU (`CUDA_VISIBLE_DEVICES` set
per rank) cannot count the others and takes every core. State its share with
`forebay.host.limits(cores=)`, which forebay takes whole rather than dividing again, or set
`forebay.tuning.Loader(threads=)`.

On a 4-GPU A100 machine, one rank per GPU pinned to its own cores delivered 35.0k images/s, against 29.9k from
unpinned ranks taking the default share. [Choosing settings](../concepts/performance.md#several-gpus-one-process-per-gpu-torchrun)
shows how a rank pins itself, and [the measurements](../concepts/performance.md#measured-on-4-a100s) give
training rates, cores per GPU and RAM. [`bench/train/multigpu.py`](https://github.com/patricksnape/forebay/blob/main/bench/train/multigpu.py) measures these layouts on
your own machine:

```bash
# 4 ranks on 4 GPUs, each pinned to 8 cores, ResNet-18 steps under DDP
python bench/train/multigpu.py run --index DATASET --gpus-per-node 4 --cores 32 --pin --batch 1024 \
    --arch resnet18 --sync ddp
# the same 4 GPUs from one process (to_torch([0, 1, 2, 3])), the loader alone
python bench/train/multigpu.py run --index DATASET --gpus-per-node 4 --cores 32 --mode devices --batch 1024
```

### Model-parallel meshes

A `DeviceMesh` can have dimensions other than data, such as tensor, pipeline or context parallel. Ranks
that differ only along those dimensions must read the **same** data.
[`forebay.data_parallel(mesh, data=[...])`][forebay.data_parallel] returns the `(size, rank)` along the
named data dimensions, which you pass as the plan's rank. The example below runs as written on the CPU,
with gloo, four processes and a 2 x 2 mesh. Processes 0 and 1 are tensor-parallel peers and read the same
rows, and processes 2 and 3 read the next slice.

```python
--8<-- "snippets/multigpu_mesh.py"
```

```text
process 0: data-parallel size 2, rank 0, reads rows [52, 47, 44, 43]
process 1: data-parallel size 2, rank 0, reads rows [52, 47, 44, 43]
process 2: data-parallel size 2, rank 1, reads rows [58, 14, 57, 16]
process 3: data-parallel size 2, rank 1, reads rows [58, 14, 57, 16]
```

## One process, several GPUs

`to_torch(device=[0, 1, 2, 3])` starts one loader per device in this process. The devices can be given as
indices, as `"cuda:N"` strings or as `torch.device`s. Device `i` is data-parallel rank `rank * n + i` of
`size * n`, and each batch is a **list** of per-device batches. Use it when a single process drives several
GPUs, as in a `DataParallel`-style loop or a notebook. By default, the loaders split the process's cores
between them. A thread count that you set in `forebay.tuning.Loader` applies to each loader. On the 4-GPU A100
machine this layout delivered 6 to 12 % less than one pinned process per GPU, and it saves one process's RAM,
about 0.5 GB, per extra GPU ([measured](../concepts/performance.md#measured-on-4-a100s)).

```python
pipe = (
    forebay.Pipeline(forebay.Plan(ds, global_batch_size=256, seed=0), forebay.Image())
    .transform(forebay.RandomResizedCrop(224), forebay.HFlip())
    .to_torch([0, 1, 2, 3])
)
for step, batches in pipe:  # batches[i]["image"] is [64, 3, 224, 224] on cuda:i
    ...
```

Combined with torchrun, a plan rank of `(nproc, r)` and a list of `n` devices give a global size of
`nproc x n`.

## World-size invariance and what runs on one GPU

The sequence of global batches does not depend on the world size. The same run on 1, 2 or 4 GPUs
therefore sees the same data per step. A per-sample augmentation is keyed by the sample's global position,
so it is the same too ([Transforms](augment.md)).

One GPU is enough to show this. The example prints the plans of each rank, the union of their slices, the
divisibility check, a device list and a resume on another world size. Both entries of the device list are
`cuda:0` here, which puts two loaders on the one GPU.

```python
--8<-- "snippets/multigpu_plans.py"
```

```text
world size 2: rank 0 reads [41, 56, 35, 48, 36, 59, 40, 12] of step 1; union == global batch: True
world size 4: rank 0 reads [41, 56, 35, 48] of step 1; union == global batch: True
ValueError: global_batch_size 10 is not divisible by world_size 4
devices: [(8, 3, 64, 64), (8, 3, 64, 64)] rows: [[52, 47, 44], [50, 62, 45]]
resumed at step 3 rank 1 of 4 reads [21, 23, 22, 0] = slice [4:8] of the global step 3: [21, 23, 22, 0]
```

The batches of one step hold the same items for any world size and shuffle. For `Shuffle.GLOBAL`,
`Blocks`, `Shuffle.NONE`, window plans and filtered plans, the slices are contiguous pieces of the one-GPU
batch, as the output above shows. With `forebay.Runs(k)`, the items are the same, but their order within
the batch depends on the world size, and so do the per-sample draws.

`Mixup` makes one draw per local batch, and `Mosaic` takes its partners from the local batch. Both depend
on the local batch by construction, so they are reproducible for a given rank layout but not across
layouts.

## Resume on a different number of GPUs

The plan is a function, so the step is all a resume needs. `state_dict()` records four things: the step,
the rank's item position, the data-parallel layout that the position belongs to, and the plan's
fingerprint. The fingerprint leaves out the rank, so it matches on any number of GPUs. `load_state_dict`
uses the position when the layout is the same, and otherwise continues at the step. Save the whole state,
and load it on any number of GPUs into a pipeline built on a new `Plan(world_size=new_size, rank=rank)`. An
audio [`Budget`][forebay.Budget] is the exception: its batches depend on the world size, so `load_state_dict`
refuses its state on another world size ([Resume](migrate-pytorch.md#resume)).

```python
torch.save({"model": ..., "data": pipe.state_dict()}, "ckpt.pt")
# later, on any number of GPUs:
pipe.load_state_dict(torch.load("ckpt.pt")["data"])
for step, batch in pipe: ...        # continues at the next global batch
```

The position differs from `step * local_batch_size` only when unreadable items have been skipped
([The plan as a function](../concepts/model.md)).
