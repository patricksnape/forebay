---
name: integrate-trainer
description: Fit a forebay pipeline into an existing training codebase (a plain PyTorch loop, torchrun/DDP, FSDP, DeepSpeed, PyTorch Lightning, Lightning Fabric, Hugging Face Accelerate, the Transformers Trainer, TRL, torchtitan or Megatron-style loops, Keras 3, JAX/Flax) and prove the integration is right. Covers what replaces the DataLoader, who shards (forebay's Plan, not the trainer's sampler), device placement, epochs and forebay.Epochs, gradient accumulation and the global batch, checkpoint and mid-epoch resume, finite evaluation, mixed precision and language-model labels. Use when asked to wire, plug or hook forebay into a trainer or training script, or to replace a training job's DataLoader with a forebay pipeline.
when_to_use: There is a training codebase and a forebay pipeline for its data, or the pipeline is being written as part of the job. For writing the pipeline itself and proving it loads the same data as the old loader, use the convert-loader skill; for making a working pipeline faster, the optimize-loader skill.
---

# Integrate forebay into a trainer

The job is done when the training job runs on forebay's batches with each concern owned by exactly one side, and a
check proves it on 1 and 2 ranks:

- forebay shards the data and the trainer does not;
- batches arrive on the right device and nothing copies them again;
- a checkpoint holds the pipeline's position, and a resume trains on exactly the batches the uninterrupted run would;
- evaluation covers every item once.

A run that only trains is not proof. Double sharding, every rank reading the same data, and a resume that repeats
or skips batches all train without an error, and the loss curve looks normal.

forebay ships no trainer integration code. Each framework the docs cover has a complete, tested example script. Your
job is to transplant its few integration lines into the user's code. The examples are written out in full in
[reference/frameworks.md](reference/frameworks.md) (Lightning, Fabric, Accelerate, the Transformers `Trainer`,
Hugging Face causal LMs in a plain loop, the `Trainer` and TRL's `SFTTrainer`, Keras 3, JAX and Flax) and [reference/training-loop.md](reference/training-loop.md) (a plain PyTorch loop with mixed
precision, mid-epoch resume and evaluation, and the same loop under `torchrun`). The docs have no example for the
rest; [reference/principles.md](reference/principles.md) gives the rules for those. Copy from the examples, and do
not write new integration patterns where an example exists.

## 0. Check the environment

```bash
python -c "import forebay; print(forebay.__version__); print(forebay.capabilities())"
python -c "import torch, lightning, transformers, accelerate" 2>&1 | tail -1   # whichever the project uses
```

Record the trainer's version. The tested examples name the versions they were checked with (end of
[reference/frameworks.md](reference/frameworks.md)), and trainer internals that the integration depends on change
between versions. For example, the Transformers `Trainer` resumes differently in versions 4 and 5.

## 1. Find the integration points

Read the training code before changing it. Fill this table, quoting `file:line` for each entry:

| Item | What to find |
|---|---|
| Framework | Plain loop, Lightning (`LightningModule`, `LightningDataModule`), Fabric, Accelerate, the Transformers `Trainer` or a subclass (TRL's trainers are subclasses), torchtitan, Megatron-LM, DeepSpeed, Keras, JAX. The launcher too: `torchrun`, `accelerate launch`, `deepspeed`, SLURM, Lightning's own. |
| Loader construction | Where the `DataLoader`, its `Dataset`, `sampler`, `collate_fn`, `batch_size`, `num_workers`, `pin_memory` and `drop_last` are set. In trainers: `train_dataloader()`, `get_train_dataloader()`, `fabric.setup_dataloaders`, `accelerator.prepare(..., loader)`, `deepspeed.initialize(training_data=)`. |
| Sharding | `DistributedSampler`, Lightning's `use_distributed_sampler`, `accelerator.prepare` on a loader (it shards and dispatches), `split_batches`, a dataset that reads `rank` or `get_worker_info` itself, and a model-parallel mesh (tensor, pipeline, context parallel) whose peers must read the same data. |
| Device placement | `.to(device)`, `.cuda()`, `non_blocking=True`, `pin_memory`, the trainer's own `_prepare_inputs`, `transfer_batch_to_device` or `send_to_device`, and `torch.cuda.set_device`. |
| Batch format | How the step reads a batch: tuple unpacking (`x, y = batch`), dict keys, `model(**batch)`. |
| Batch size | Per-rank batch, world size, gradient accumulation steps, and what the code calls the "global" or "effective" batch. |
| Epochs | `sampler.set_epoch`, `max_epochs` or `max_steps`, `len(loader)` used for schedules, steps-per-epoch arithmetic. |
| Checkpoints | What is saved and where: `torch.save`, Lightning's checkpoint callback, `accelerator.save_state`, `Trainer` checkpoints, `engine.save_checkpoint`, DCP. What a resume restores, and whether it skips batches to catch up. |
| Evaluation | Validation and test loaders, how metrics are reduced over ranks, `drop_last` on them. |
| Precision | autocast, `GradScaler`, the trainer's precision flag (`precision="bf16-mixed"`, `bf16=True`), and any input dtype casts. |
| Labels | For language models: who shifts the targets (the model, as Hugging Face causal LMs do, or the loss code). |

If a forebay pipeline does not exist yet, write it with the convert-loader skill first and keep its check. This
skill assumes the pipeline delivers the right data. It makes sure the trainer consumes that data correctly.

## 2. Make the changes

The rules are the same in every framework. Section 3 says where each rule lands per framework.

**What replaces the DataLoader.** A plain loop takes `pipe.steps()`, which never ends, or
`pipe.epoch(e)`, which is one epoch. The pipeline itself is not iterable. A trainer that takes a data loader gets `forebay.Epochs(pipe)`, which yields one
epoch's batch dicts per pass and has `len`, `set_epoch`, `state_dict` and `load_state_dict`. Never wrap a pipeline
in a torch `DataLoader` or an `IterableDataset`. Workers would fork it, and the trainer would shard and collate it
again.

**Sharding: forebay only.** Build the plan with the data-parallel layout,
`forebay.Plan(..., world_size=, rank=)`, taken from the trainer at the point where it is known (a DataModule's
`setup`, after `fabric.launch()`, from `accelerator.num_processes` / `process_index`, or from
`TrainingArguments.world_size` / `process_index`). Then turn off every other sharding: Lightning's
`use_distributed_sampler=False`, no `DistributedSampler`, no `fabric.setup_dataloaders` or `accelerator.prepare`
for the pipeline, and no `training_data=` for DeepSpeed. Under a model-parallel mesh, peers along the tensor,
pipeline or context dimensions read the same data: `size, rank = forebay.data_parallel(mesh, ["dp"])`, with the
mesh's data dimension names. Forgetting `world_size` and `rank` makes every rank train on the same batch.

**Global batch.** `Plan(global_batch_size=)` is one step's batch summed over the data-parallel ranks:
`per_rank_batch * world_size`. It must divide by `world_size`. Under gradient accumulation, one forebay step is one
micro-batch. The optimizer's batch is `global_batch_size * accumulation_steps`, and an optimizer step consumes
`accumulation_steps` forebay steps. Keep the code's names honest. If the old code's "global batch" meant the
optimizer batch, do not pass that number to `Plan`.

**Device.** `to_torch(device)` with this rank's device: `trainer.strategy.root_device`, `fabric.device`,
`accelerator.device`, `TrainingArguments.device`, or `cuda:{LOCAL_RANK}` after `torch.cuda.set_device`. Batches
arrive on that device, ready on the current CUDA stream. Remove `pin_memory`, `num_workers`, `persistent_workers`
and `prefetch_factor`, and remove the loop's own `.to(device)` calls (a trainer's own move to the same device does
nothing and can stay). A bare `to_torch("cuda")` built before `torch.cuda.set_device` puts every rank's pipeline on
GPU 0.

**Batch format.** A batch is a dict: the sources' tensors on the device, and `row`, `position` and `epoch` as int64
NumPy arrays on the host, with `failures` and `skipped` as counts. Change the step to read keys
(`batch["image"]`, `batch["label"]`). Do not change forebay to emit tuples. Trainers that pass the whole batch to
the model (`model(**batch)`, the Transformers `Trainer`'s default `compute_loss`) need a `compute_loss` or step
that picks the keys.

**Epochs.** Remove `sampler.set_epoch(e)`. A plain loop either runs `pipe.epoch(e)` for each `e` or runs the
endless stream and counts `plan.steps(e)` steps per epoch. Step numbers are global: the step within
epoch `e` is `step - plan.epoch_bounds(e)[0]`. `forebay.Epochs` moves to the next epoch after each full pass, and
it follows `set_epoch` when the trainer calls it. After a resume, `len(Epochs)` is the whole epoch by default
(`EpochLength.WHOLE`, what Lightning expects). The Transformers `Trainer` runs `len()` more steps, so it needs
`length=forebay.EpochLength.LEFT`. Schedules that use `len(loader)` get `plan.steps(e)` or `len(Epochs)`.

**Checkpoint and resume.** Save `pipe.state_dict()` (or `Epochs.state_dict()`) in the same checkpoint as the model
and optimizer, at an optimizer step, and call `load_state_dict` before iterating again. The pipeline then
continues at the saved step, with the same samples and augmentation draws, on any number of ranks (an audio
`forebay.Budget` only on the world size it was saved on). Turn off every
"skip the batches already seen" mechanism of the trainer, because the pipeline is already there. The Transformers
`Trainer` needs `ignore_data_skip=True` (version 4) or a `get_resumed_dataloader` that returns the loader as it is
(version 5). Save the state dict, not the pipeline object. A trainer that saves only a step count can resume with
`pipe.steps(start_step=step)`, which is exact only when no reads failed. Prefer a saved state dict.

**Evaluation.** Use its own plan with `shuffle=forebay.Shuffle.NONE`, `last=forebay.Last.PARTIAL`, the same
`world_size` and `rank`, and `.to_torch(device, max_failures=0)`. Run one pass with `pipe.epoch(0)`, or use
`forebay.Epochs(val_pipe, advance=False)` for a trainer. The last step can give some ranks fewer items or none (an
empty batch). Sum the metric's numerator and its count over the ranks before dividing, rather than averaging
per-rank means. Under DDP, a rank with an empty batch still runs the forward pass (see
[reference/training-loop.md](reference/training-loop.md), "Partial evaluation batches").

**Precision.** Leave the pipeline's output as it is: `float32` after `Normalize`, `uint8` without it, and int64 token
ids. autocast and the trainer's precision setting cover the model. A "true half" precision mode casts floating
inputs itself, on the device.

**Language models.** `Plan(units=forebay.TokenWindows(seq_len))` with a `forebay.Tokens()` source delivers `tokens` of shape `(B, seq_len + 1)`. The inputs are
`tokens[:, :-1]` and the next-token targets are `tokens[:, 1:]`. `loss_mask`, `position_ids`, `segment_ids` and
`cu_seqlens` are aligned with the inputs and targets, not with the whole window. Hugging Face causal LMs shift
`labels` themselves. [reference/frameworks.md, "Causal language
models"](reference/frameworks.md#causal-language-models) has tested examples that pass these batches without losing
or double-shifting a target, and [reference/principles.md](reference/principles.md) the rules behind them.

**Runtime settings.** Keep `forebay.Tuning` (from the optimize-loader skill) in the training code:
`to_torch(device, tuning=forebay.Tuning.load(...))`. Several ranks on one machine share its cores; see the
multi-GPU guide's "Cores per rank" (https://forebay.readthedocs.io/en/latest/guides/multi-gpu/#cores-per-rank).

## 3. Per framework

| Framework | Tested example | What goes where |
|---|---|---|
| Plain PyTorch loop, `torchrun` / DDP | [training-loop.md](reference/training-loop.md) (the DDP section is not run by the tests) | loop over `pipe.steps()` or `pipe.epoch(e)`; `Plan(world_size=dist.get_world_size(), rank=dist.get_rank())`; `to_torch(local_rank)`; `state_dict()` in the checkpoint; evaluation counts summed with `all_reduce` |
| PyTorch Lightning | [frameworks.md, "PyTorch Lightning"](reference/frameworks.md#pytorch-lightning) | pipelines built in the DataModule's `setup`, from `self.trainer.world_size`, `global_rank` and `strategy.root_device`; `train_dataloader()` returns `forebay.Epochs(pipe)`; validation `Epochs(..., advance=False)`; `use_distributed_sampler=False`; Lightning saves and restores `Epochs.state_dict` itself |
| Lightning Fabric | [frameworks.md, "Lightning Fabric"](reference/frameworks.md#lightning-fabric) | your loop over the pipeline; no `setup_dataloaders`; `fabric.save(path, {..., "pipe": pipe.state_dict()})` (the state dict, since `fabric.save` rebuilds dataclasses) |
| Hugging Face Accelerate | [frameworks.md, "Hugging Face Accelerate"](reference/frameworks.md#hugging-face-accelerate) | `prepare` the model and optimizer only; `accelerator.register_for_checkpointing(pipe)` puts the position in `save_state`; count optimizer steps with `accelerator.sync_gradients` |
| Transformers `Trainer` | [frameworks.md, "Transformers `Trainer`"](reference/frameworks.md#transformers-trainer) | a subclass whose `get_train_dataloader` returns `Epochs(pipe, length=forebay.EpochLength.LEFT)` and `get_eval_dataloader` returns `Epochs(val, advance=False)`; `compute_loss` reads forebay's keys; `label_names=["label"]`; `eval_dataset` set; a `TrainerCallback` saves the state next to each checkpoint and restores it in `on_train_begin`; `ignore_data_skip` (v4) or `get_resumed_dataloader` (v5) |
| Keras 3 (PyTorch backend) | [frameworks.md, "Keras 3"](reference/frameworks.md#keras-3) | a generator for `fit` with `steps_per_epoch=plan.steps(0)`; resume only at an epoch's start, so the position is saved at an epoch's end; one process |
| JAX and Flax | [frameworks.md, "JAX and Flax"](reference/frameworks.md#jax-and-flax) | `Plan(world_size=jax.process_count(), rank=jax.process_index())`; `to_jax(device)`; `jax.make_array_from_process_local_data` joins the shares into one global array; `pipe.state_dict()` next to the model state (Orbax or your own) |
| TRL `SFTTrainer` | [frameworks.md, "TRL's `SFTTrainer`"](reference/frameworks.md#trls-sfttrainer) | the `Trainer` subclass pattern on `SFTTrainer`; `SFTConfig(dataset_kwargs={"skip_prepare_dataset": True})` and a one-row placeholder `train_dataset`; `compute_loss` passes `input_ids`, `position_ids`, `labels` and `shift_labels` to TRL's; other TRL trainers: [principles.md, "TRL"](reference/principles.md#trl) |
| Hugging Face causal LMs in any loop | [frameworks.md, "Causal language models"](reference/frameworks.md#causal-language-models) (a plain loop and the `Trainer`) | `input_ids=tokens[:, :-1]`, `labels=shift_labels=` the targets with -100 where `loss_mask` is 0, `position_ids` and `use_cache=False` for packed documents; with the `Trainer`, a `.map` adds `labels` so `num_items_in_batch` counts them; rules: [principles.md](reference/principles.md#language-models-and-hugging-face-causal-lms) |
| FSDP, DeepSpeed | none (data handling as DDP) | [principles.md, "FSDP and DeepSpeed"](reference/principles.md#fsdp-and-deepspeed) |
| torchtitan, DeviceMesh loops | none (the mesh rule is documented) | [principles.md, "torchtitan"](reference/principles.md#torchtitan-and-other-devicemesh-loops) |
| Megatron-LM | none (the batch format is: `zoo/lm_megatron`) | [principles.md, "Megatron-LM"](reference/principles.md#megatron-lm) |

Where a framework has an example, change the user's code toward it line by line. Keep the user's model, optimizer,
logging and config system. Change only the data path and the checkpoint.

## 4. Prove it

Run every check in [reference/checks.md](reference/checks.md) before calling the integration done. Each prints
its numbers:

1. **Sharding, on 1 and 2 ranks.** At each step, the ranks' rows are disjoint, and together they make the
   single-rank global batch of the same step. For `Shuffle.GLOBAL`, `NONE` and `Blocks`, the rows also come in
   rank order. Two CPU processes (gloo) are enough when the machine has one GPU.
2. **Against the old loader.** Each epoch covers the same rows the old loader did, with the same per-optimizer-step
   sample count. Batches match step for step only with `shuffle=forebay.Shuffle.NONE` against a sequential sampler.
   A shuffled forebay plan cannot reproduce torch's permutation, and it does not have to.
3. **Mid-epoch resume.** Stop at an optimizer step inside an epoch, resume in a new process, and compare the rows
   from there on with the uninterrupted run's. The first batch after the resume must be exactly the next one.
4. **Evaluation.** One pass over all ranks covers each item exactly once, and the metric equals a single-rank pass.
5. **Devices and copies.** Each rank's tensors are on its own device, and `nvidia-smi` shows one process per GPU.
   No host round trip happens between the pipeline and the model.
6. **No silent replacements.** `batch["failures"]` is 0, or reported.
7. **Throughput.** Measure the training rate with the real step against the old loader, using the optimize-loader
   skill's method (`scripts/measure.py` with `step=`, `pipe.ceiling(train_step)`, `pipe.explain()`).

A check that fails is the finding. Fix the integration. Do not loosen the check.

## 5. Failure modes

| Symptom | Likely cause | How to see it |
|---|---|---|
| Each rank trains on fewer rows per step than `global_batch_size // world_size`, or an epoch has fewer steps than `plan.steps(0)` | double sharding: the plan has `rank`, and the trainer's sampler or `prepare` shards again | per-rank rows per epoch; `len(loader)` against `plan.steps(0)` |
| Every rank trains on the same rows | plan built without `world_size` / `rank`, or with the rank before the trainer knew it (at import, before `launch`) | check 1: rows of rank 0 and rank 1 at one step are equal |
| GPU 0 has N processes, the other GPUs idle on decode, OOM on GPU 0 | `to_torch("cuda")` before `torch.cuda.set_device`, or a hard-coded `cuda:0` | `nvidia-smi`; `batch["image"].device` per rank |
| Resumed run repeats or skips some batches | pipeline state not saved or not loaded, saved at a micro-batch rather than an optimizer step, or the trainer skipping batches that the pipeline already skipped | check 3, with the offset printed |
| Resume raises "saved from a different plan" | the plan changed between save and resume (seed, batch, dataset, `where`) | the error names the fields; resume with the same plan |
| Transformers `Trainer` stops early or runs long after a resume | `Epochs` without `length=EpochLength.LEFT`, or both `ignore_data_skip` and the pipeline skipping | the step count of the resumed epoch |
| `TypeError` on `model(**inputs)` or unpacking | the batch is a dict with host metadata keys | override the step or `compute_loss` to pick keys |
| Validation accuracy differs between 1 and N ranks | per-rank means averaged, an empty last batch skipped, or `Last.DROP` / `WRAP` on the eval plan | check 4 |
| Loss is higher on language models, or the first target is lost | labels shifted twice (forebay targets handed to a model that shifts), or the last target of each window dropped | [principles.md](reference/principles.md#language-models-and-hugging-face-causal-lms) |
| Throughput lower than the old loader | the trainer copies batches to the host, `pin_memory` on device tensors, a pipeline built per epoch, or ranks fighting over cores | check 7, `pipe.explain()`, then the optimize-loader skill |
| Hang at the first step or at evaluation | one rank skipped a collective: an empty evaluation batch not run through the DDP model, or ranks with different step counts from different plans | rank logs at the hang; every rank must build the same plan |

## 6. Report

End with:

- the integration table from step 1, with what changed at each point (`file:line`);
- the framework and version, and which tested example the code follows (or "principles only" for frameworks without
  one);
- each check from step 4 with its numbers and pass or fail, on 1 and 2 ranks;
- the training rate before and after on the named machine, with `explain()`'s verdict;
- anything not integrated and why. For example, a trainer feature that needs a torch `DataLoader`, or a resume
  path that saves only a step count.
