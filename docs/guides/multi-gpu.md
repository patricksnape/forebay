# Multi-GPU

Suppose you train on four GPUs with a batch of 256 images. Each GPU receives
64 images. With the default shuffle, putting the four groups back together
gives you the same 256 images in the same order as a single GPU would receive.

The **global batch size** is the total across all processes. The **world size**
is the number of processes sharing that batch. Each process has a **rank**,
a number from zero to `world_size - 1` that tells it which slice to read.

## See which images each rank gets

Use the `data/ds` index from [Read your first batch](../getting-started/first-pipeline.md).
You can try this on a CPU. [`plan.view()`](plan-view.md) lists the rows without
decoding any images. Start with a batch of eight so you can see every row.

```python
--8<-- "snippets/multigpu_plans.py:split"
```

```text
global batch: [243, 133, 160, 91, 114, 11, 113, 83]
rank 0: [243, 133, 160, 91]
rank 1: [114, 11, 113, 83]
```

Both ranks use the same dataset, seed and global batch size. Each can work
out its own slice without asking the other process for the shuffled order.
The assertion checks that the slices reproduce the original batch.

## What changes when you add GPUs? { #world-size-invariance-and-what-runs-on-one-gpu }

Keep the global batch size at eight and increase the world size from two
to four. This checks the first four steps and prints the rows at step 1.

```python
--8<-- "snippets/multigpu_plans.py:compare"
```

```text
2 ranks, step 1: [[204, 254, 67, 182], [68, 118, 62, 13]]
4 ranks, step 1: [[204, 254], [67, 182], [68, 118], [62, 13]]
ValueError: global_batch_size 10 is not divisible by world_size 4
```

The first rank now reads two images instead of four. The last line comes
from deliberately asking for ten images across four ranks. Choose a global
batch size divisible by the world size. You can check the result with
[`plan.local_batch_size`][forebay.Plan.local_batch_size].

Several choices affect what stays the same when you change the world size.

- With `Shuffle.GLOBAL`, `Shuffle.NONE` and `Blocks`, each rank gets a
  contiguous slice. A sample at the same global position keeps its
  [random draws](../concepts/randomness.md).
- With `Runs(k)`, the batch has the same members, but their order within
  the batch and their random draws can change.
- [Mixup and CutMix](augment.md#mixup-and-cutmix) and [Mosaic](augment.md#mosaic)
  combine images within a rank. Changing the slice can change the partners.

## One process per GPU (torchrun)

Save this example as `multigpu_torchrun.py` alongside the `data/` directory.
It reads one batch and prints the rows for the current process. Running it
with `python` gives you one process. Running it with `torchrun` sets the
rank and world size for each process.

```python
--8<-- "snippets/multigpu_torchrun.py"
```

Run two processes on the CPU to check the split, even on a machine with a
single GPU. The following command hides CUDA devices for this run on Linux.

```bash
CUDA_VISIBLE_DEVICES="" torchrun --standalone --nproc-per-node=2 multigpu_torchrun.py
```

```text
rank 0 on cpu, step 0: [243, 133, 160, 91]
rank 1 on cpu, step 0: [114, 11, 113, 83]
```

The lines can appear in either order. Compare each line with the row numbers
from the [plan preview](#see-which-images-each-rank-gets).

On a machine with four GPUs, run one process per device.

```bash
torchrun --standalone --nproc-per-node=4 multigpu_torchrun.py
```

`RANK` identifies the process across all machines. `LOCAL_RANK` selects a GPU
on this machine. If you omit the rank and world size from the plan, each
process gets the entire batch. Forebay warns about this when the processes
have joined a `torch.distributed` group. Pass `world_size=1` if you want
every process to read the same samples.

Forebay divides the data. Your training framework synchronises the model.
See the [distributed PyTorch loop](../examples/train.md#the-same-loop-under-torchrun-ddp)
for gradient synchronisation and validation, or [Training frameworks](trainers.md)
to connect an existing trainer.

### Cores per rank

All processes on a machine share its CPU cores. If eight processes can each
see all eight GPUs on a 32-core machine, Forebay gives each process four decode
threads by default.

If each process can see only its own GPU, it may try to use all 32 cores.
Give each process its share with `forebay.host.limits(cores=4)` or set
`forebay.tuning.Loader(threads=4)` explicitly. [Choosing settings](../concepts/performance.md#several-gpus-one-process-per-gpu-torchrun)
covers CPU affinity and [measurements on four A100s](../concepts/performance.md#measured-on-4-a100s).

<details markdown="1">
<summary>Compare both process layouts on your machine</summary>

Run [the benchmark](https://github.com/patricksnape/forebay/blob/main/bench/train/multigpu.py)
from the repository root. Replace `DATASET` with your image index. The first
command includes training. The second measures the loader alone.

```bash
# 4 ranks on 4 GPUs, each pinned to 8 cores, ResNet-18 steps under DDP
python bench/train/multigpu.py run --index DATASET --gpus-per-node 4 --cores 32 --pin --batch 1024 \
    --arch resnet18 --sync ddp
# the same 4 GPUs from one process (to_torch([0, 1, 2, 3])), the loader alone
python bench/train/multigpu.py run --index DATASET --gpus-per-node 4 --cores 32 --mode devices --batch 1024
```

</details>

### Model-parallel meshes

Some processes work together on the same examples. In a 2 × 2 mesh with
data and tensor parallelism, processes 0 and 1 need identical inputs.
Processes 2 and 3 share the other half of the batch.

Use [`forebay.data_parallel`][forebay.data_parallel] to get the size and rank
along the data dimension. Save this as `multigpu_mesh.py` and run it
with `python multigpu_mesh.py`. It starts four CPU processes using Gloo.

```python
--8<-- "snippets/multigpu_mesh.py"
```

```text
process 0: data-parallel size 2, rank 0, reads rows [243, 133, 160, 91]
process 1: data-parallel size 2, rank 0, reads rows [243, 133, 160, 91]
process 2: data-parallel size 2, rank 1, reads rows [114, 11, 113, 83]
process 3: data-parallel size 2, rank 1, reads rows [114, 11, 113, 83]
```

Notice that the data-parallel world size is two, even though there are four
processes. The two groups see the same slices as the two ranks in the first
example.

## One process, several GPUs

If a single Python process drives several GPUs, pass a list of devices to
`.to_torch()`. For example, `.to_torch([0, 1])` returns a list of two batches
at each step, one on each GPU.

Continue in the session where you defined `plan(size, rank)` in the
[first example](#see-which-images-each-rank-gets). This example uses the
same CUDA device twice so you can inspect both batches on one GPU.

```python
--8<-- "snippets/multigpu_plans.py:devices"
```

```text
shapes: [(4, 3, 64, 64), (4, 3, 64, 64)]
rows: [[243, 133, 160, 91], [114, 11, 113, 83]]
```

Each batch contains four images. If each of `size` processes drives `n` GPUs,
device `i` in process `rank` takes slice `rank * n + i` out of `size * n` slices.
See [Choosing settings](../concepts/performance.md#one-process-several-gpus)
for the memory and CPU costs of each layout.

## Resume on a different number of GPUs

Save `pipe.state_dict()` alongside the model and optimiser. When you restart,
build a plan with the new world size and rank. Load the saved state on every
rank before requesting a batch.

Try it on one GPU. Read three batches with a single rank, then resume as
rank 1 of 4 using the `pipeline` function above.

```python
--8<-- "snippets/multigpu_plans.py:resume"
```

```text
global batch at step 3 [130, 95, 4, 162, 85, 116, 73, 247]
rank 1 of 4: [4, 162]
```

Steps 0, 1 and 2 have already run. Each rank now takes two images from
step 3. Rank 1 gets the third and fourth images, rows 4 and 162.

Forebay records the next step, the rank's position, the parallel layout and
a fingerprint of the plan. With the same layout it can reuse the position.
When the layout changes it uses the global step to find the new slice.
[Audio batches with a budget](audio.md#budget-batching) depend on the
world size, so they require the same world size on restart.
