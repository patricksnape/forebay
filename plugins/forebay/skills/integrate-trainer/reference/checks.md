# Proving an integration

Each check runs the **user's training code**, with its real launcher, for a few dozen steps on a small model or a
small slice of the data. Each one prints its numbers. Run every check on 1 rank and on 2 ranks. When the machine
has one GPU, run 2 ranks as CPU processes (gloo backend; Lightning `accelerator="cpu", devices=2`; `accelerate
launch --cpu --num_processes 2`; `torchrun --nproc-per-node 2` with `init_process_group("gloo")`). The tested
examples in [frameworks.md](frameworks.md) run their own checks the same way: they record the rows each batch held,
then compare the rows across ranks and across a resume.

## Recording what was trained on

Record `batch["row"]` (int64 NumPy, on the host) where the **training step** receives the batch, not where the
loader yields it. That position catches a trainer that fetches ahead or drops batches. Examples: `training_step`
in Lightning, `compute_loss` in the Transformers `Trainer` (only when `model.training`), and the loop body
elsewhere.

```python
import numpy as np

ROWS: list[np.ndarray] = []                   # one entry per micro-batch this rank trained on

def record(batch):                             # call at the top of the training step
    ROWS.append(np.asarray(batch["row"]))

# at the end of the run, on every rank:
np.save(f"rows-{rank}.npy", np.stack(ROWS))   # all batches of a plain training plan have the same length
```

The reference is the pipeline with the same plan arguments on one rank, read without training. Build it with the
user's own pipeline-building code and only `world_size=1, rank=0` changed:

```python
def reference_rows(make_pipe, steps: int) -> list[np.ndarray]:
    """The global batch's rows for steps 0..steps-1: what all ranks together must train on."""
    pipe, out = make_pipe(world_size=1, rank=0), []
    for step, batch in pipe:                   # endless stream of global steps
        out.append(np.asarray(batch["row"]))
        if step + 1 == steps:
            return out
    return out
```

## 1. Sharding: no double sharding, no duplicated ranks

```python
every = [np.load(f"rows-{r}.npy") for r in range(world_size)]          # [world_size][steps, B_local]
ref = reference_rows(make_pipe, steps=len(every[0]))
ok_disjoint = all(len(np.unique(np.concatenate(s))) == sum(map(len, s)) for s in zip(*every))
ok_union = all(np.array_equal(np.sort(np.concatenate(s)), np.sort(r)) for s, r in zip(zip(*every), ref))
ok_order = all(np.array_equal(np.concatenate(s), r) for s, r in zip(zip(*every), ref))
print(f"world size {world_size}: disjoint {ok_disjoint}, union == global batch {ok_union}, "
      f"in rank order {ok_order}, local batch {every[0].shape[1]}, steps {len(ref)}")
```

- `disjoint` False: the ranks read the same rows. The plan was built without `world_size` / `rank`, or with the
  wrong ones.
- `union` False with `disjoint` True: each rank reads less than its share. Something shards a second time (a
  sampler, `prepare`, `split_batches`), or batches are being dropped.
- `in rank order` is expected for `Shuffle.GLOBAL`, `NONE`, `Blocks`, window plans and filtered plans. With
  `forebay.Runs(k)` only the union holds.
- Compare the step counts too. The number of micro-batches a rank trained in one epoch must equal
  `pipe.steps_per_epoch(0)`, and `len(loader)` as the trainer sees it must agree.

With gradient accumulation, `ref` has `accumulation_steps` entries per optimizer step. The comparison above is per
micro-batch, which is what it should be.

## 2. Against the old loader

The integration must not change what an epoch trains on. Over one epoch, compare the multiset of rows, and the
number of samples per optimizer step, with the old loader's on the same data. The convert-loader skill's
[verify.md](../../convert-loader/reference/verify.md) has the row and label check. Compare by row key
(`forebay.row_keys`), not by index. Expect the same rows. Expect different counts only where the plan's `last=`
differs from the old `drop_last` (`Last.WRAP`, the default, fills the last step from the next epoch).

Batches match the old loader step for step only when neither side shuffles (`shuffle=forebay.Shuffle.NONE`
against `shuffle=False`), and only when the per-rank split is the same. `DistributedSampler` deals rows out round
robin, while forebay gives each rank a contiguous slice. Do not try to match a shuffled torch order. The
distribution checks in verify.md cover the random parts.

## 3. Mid-epoch resume

Run A trains to step `N`, saving a checkpoint at optimizer step `k` in the middle of an epoch. Run B is a **new
process** that resumes from that checkpoint and trains to `N`. Both record rows.

```python
a = np.load("rows-A-0.npy"); b = np.load("rows-B-0.npy")
done = len(a) - len(b)                         # micro-batches A trained before the checkpoint
print(f"resumed after micro-batch {done} (expected {k * accumulation_steps}); "
      f"next batch exact {np.array_equal(a[done], b[0])}; all after equal {np.array_equal(a[done:], b)}")
```

- `done` must be `k * accumulation_steps`, counted from the start. Lightning also steps at an epoch's odd last
  micro-batch, which shifts the count (see its example).
- An offset by a whole number of batches means the state was saved at the wrong point, or that the trainer skips
  batches that the pipeline already skipped.
- The state dict saved at the checkpoint holds `step`. That step must be the first global step of run B.
- Also resume on the other world size (save on 2 ranks, resume on 1). The global batches from the resume point on
  must equal the reference's.

## 4. Evaluation covers every item once

```python
seen = []                                      # per rank, inside the evaluation loop: seen.append(batch["row"])
# gather all ranks' rows (save per rank, or all_gather_object), then on rank 0:
rows = np.concatenate(all_ranks_seen)
print(f"items {len(rows)}, unique {len(np.unique(rows))}, expected {expected_items}")
```

`expected_items` is the evaluation set's size after its `where=` filter: the number of rows the old evaluation
loader yielded with `drop_last=False`. The evaluation must give `len(rows) == len(np.unique(rows)) ==
expected_items`. Then compare the metric on 2 ranks with the metric on 1. Metrics that are sums (correct
predictions, summed loss, target counts) must agree exactly up to float reduction order. Metrics that differ
point to per-rank means being averaged, or to an empty last batch being skipped.

## 5. Devices and copies

On every rank, before the batch reaches the trainer:

```python
x = batch["image"]                              # or batch["tokens"]
print(rank, x.device, x.dtype, x.is_contiguous())
```

The device must be this rank's GPU (`cuda:LOCAL_RANK`), not `cuda:0` on every rank. While training runs,
`nvidia-smi` must show one training process per GPU. An extra process on GPU 0 means a pipeline or a CUDA context
was created there. No host round trip should happen between the pipeline and the model. Search the step for
`.cpu()`, `.numpy()`, `.tolist()` and `pin_memory` on batch tensors. A short profile
(`torch.profiler.profile(activities=[CPU, CUDA])` over a few steps) shows `Memcpy DtoH` / `HtoD` of batch-sized
tensors if one does.

## 6. No silent replacements

Assert `batch["failures"] == 0 and batch["skipped"] == 0` on the check's batches. On real data, log both during
training. Evaluation pipelines use `.to_torch(device, max_failures=0)`, so a failed read raises.

## 7. Throughput

Use the optimize-loader skill's method ([benchmarking.md](../../optimize-loader/reference/benchmarking.md),
[measure.py](../../optimize-loader/scripts/measure.py)): an idle machine, warm data, at least 10 batches and 20
seconds after warm-up, and three repeats back to back.

```python
from measure import measure                   # plugins/forebay/skills/optimize-loader/scripts/measure.py
print(measure(lambda: iter(old_loader), step=old_train_step))       # the old loader with the real step
print(measure(lambda: pipe, step=train_step))      # step gets each batch (the step number is dropped)
print(pipe.ceiling(train_step))                                     # the step with free data
pipe.explain()                                                      # after a few hundred real steps
```

Then compare the trainer's own logged samples per second before and after on the same launcher. That number
includes whatever the trainer does to the batch. A forebay rate that drops by a large factor inside the trainer
(and not in `measure`) points to the integration: an extra copy, a pipeline rebuilt per epoch, or ranks sharing
too few cores. If training waits for data, hand over to the optimize-loader skill.
