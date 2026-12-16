# Training frameworks

forebay works with the common training frameworks, without a torch `DataLoader`. Each section below is a complete script
that trains a small classifier on the toy images from [Read your first batch](../getting-started/first-pipeline.md).

Every script also checks the two things that usually go wrong: that each process reads its own share of every batch, and
that a resumed run trains on the same samples as one that was never interrupted.

## What every framework needs

```python
# 1. The framework's rank goes into the plan, and the batch size is the global one.
plan = forebay.Plan(
    ds, global_batch_size=256, seed=0, world_size=world_size, rank=rank
)

# 2. The framework's device goes into the output.
pipe = forebay.Pipeline(plan).image().transform(*ops).to_torch(device)

# 3. A trainer that expects a DataLoader gets a forebay.Epochs.
train_loader = forebay.Epochs(pipe)
val_loader = forebay.Epochs(val_pipe, advance=False)

# 4. The pipeline's position is saved with the model.
checkpoint = {"model": model.state_dict(), "data": pipe.state_dict()}
```

1. **Let forebay divide the data.** Turn off the framework's own sharding, and do not pass the pipeline to a call that
   wraps data loaders, such as `accelerator.prepare`.
2. **Deliver to the right device.** Batches then arrive on the GPU, and the framework has nothing to move.
3. **Wrap the pipeline only if the trainer needs it.** [`forebay.Epochs`][forebay.Epochs] yields one epoch per pass and has
   the methods that trainers call. If you write the loop yourself, iterate `pipe.epoch(e)`.
4. **Save the position at an optimizer step.** Between two optimizer steps, some batches have been consumed whose gradients
   are not yet applied.

Evaluation uses its own pipeline, whose plan has `last=forebay.Last.PARTIAL`, so that every sample is seen once.

These are the names each framework uses:

| framework | rank and number of processes | device | turn off its sharding with |
|---|---|---|---|
| Lightning | `trainer.global_rank`, `trainer.world_size` | `trainer.strategy.root_device` | `use_distributed_sampler=False` |
| Fabric | `fabric.global_rank`, `fabric.world_size` | `fabric.device` | no call to `fabric.setup_dataloaders` |
| Accelerate | `accelerator.process_index`, `accelerator.num_processes` | `accelerator.device` | no data loader in `accelerator.prepare` |
| Transformers | `args.process_index`, `args.world_size` | `args.device` | overriding `get_train_dataloader` |

After resuming in the middle of an epoch, trainers disagree on what `len()` of a loader means. Lightning expects the
length of the whole epoch, which is the default. The Transformers `Trainer` expects the steps that remain: pass
`forebay.Epochs(pipe, length=forebay.EpochLength.LEFT)`.

The sections below show the details:

| framework | how batches go in | where the position is saved | several processes |
|---|---|---|---|
| [PyTorch Lightning](#pytorch-lightning) | `forebay.Epochs`, from the DataModule | Lightning's checkpoint | `devices=N` |
| [Lightning Fabric](#lightning-fabric) | your loop | `fabric.save` | `devices=N` |
| [Accelerate](#hugging-face-accelerate) | your loop | `accelerator.save_state` | `accelerate launch`, `torchrun` |
| [Transformers `Trainer`](#transformers-trainer) | `forebay.Epochs`, from `get_train_dataloader` | a callback, next to each checkpoint | `torchrun` |
| [Causal language models](#causal-language-models) | a plain loop, the `Trainer` or TRL's `SFTTrainer` | as above | as above |
| [Keras 3](#keras-3) | a generator for `fit` | a callback, at the end of an epoch | one process |
| [JAX and Flax](#jax-and-flax) | your loop | your checkpoint | `jax.distributed` |

## PyTorch Lightning

The pipelines are built in the DataModule's `setup`, where the trainer's rank and device are known. A
`forebay.Epochs` wraps each one: one epoch per pass, batch dicts, and the epoch and position as state. Lightning
calls `state_dict` when it saves a checkpoint and `load_state_dict` when it resumes.

```python
--8<-- "snippets/trainer_lightning.py"
```

`python trainer_lightning.py` trains on one GPU, `--devices 4` on four, and `--devices 2 --cpu` on two CPU
processes:

```text
rank 0: 18 batches of 32, val acc 0.50
rank 0: resumed after batch 9, the same rows as the first run: True
world size 1: no row is in two ranks' shares of a step: True
```

`max_steps` counts optimizer steps. With `accumulate_grad_batches=2` and 7 batches an epoch, Lightning also
steps at each epoch's odd last batch, so optimizer step 5 comes after batch 9.

## Lightning Fabric

The loop is yours, so the pipeline needs no wrapper: the loop iterates it, and the checkpoint holds its
`state_dict()`. Put the state dict in the checkpoint, not the pipeline itself: `fabric.save` rebuilds
dataclasses, and a `Pipeline` is a frozen one.

```python
--8<-- "snippets/trainer_fabric.py"
```

```text
rank 0: 20 batches of 32; resumed at batch 10, same rows: True
world size 1: no row is in two ranks' shares of a step: True
```

## Hugging Face Accelerate

`accelerator.prepare` takes the model and the optimizer. `accelerator.register_for_checkpointing(pipe)`
puts the pipeline's position into every `save_state` and restores it in `load_state`. An `Accelerator`
keeps every object registered with it, so resume in a new process, as a real resume is:

```python
--8<-- "snippets/trainer_accelerate.py"
```

```text
$ python trainer_accelerate.py
rank 0: 20 batches of 32, state saved at optimizer step 5 (batch 10)
world size 1: no row is in two ranks' shares of a step: True
$ python trainer_accelerate.py --resume ckpt-accelerate/step5
rank 0: resumed at batch 10, the same rows as the first run: True
```

Several GPUs: `accelerate launch --multi_gpu --num_processes 4 trainer_accelerate.py`, or `torchrun`.

## Transformers `Trainer`

A `Trainer` subclass returns the pipelines from `get_train_dataloader` and `get_eval_dataloader`, and
computes the loss from forebay's batch dict. On resume, the pipeline continues from its saved step, so the
Trainer must not read and discard the epoch's batches up to the checkpoint:

- Transformers 5 counts the batches already trained and asks `get_resumed_dataloader` for a loader that
  skips them. The subclass returns the pipeline as it is, already at that batch, after checking that the
  two counts agree. The Trainer's own count of the epoch's batches then stays right, which decides where each
  gradient accumulation step ends.
- Transformers 4 has no such method. There, `ignore_data_skip=True` tells the Trainer there is nothing to skip.

The example sets `ignore_data_skip` for whichever version is installed. Two more `TrainingArguments` matter:

- `label_names=["label"]`, forebay's key, so evaluation goes through `compute_loss`.
- `eval_dataset` must be set for evaluation during training. The pipeline serves as one.

A callback saves the position next to each checkpoint and restores it when training begins. The Trainer
measures the epoch's length before that, so it plans with the whole epoch. `Epochs.set_epoch` follows the
Trainer's epochs, and after a resume its length is the steps left in that epoch.

```python
--8<-- "snippets/trainer_transformers.py"
```

```text
$ python trainer_transformers.py
rank 0: 18 batches of 32, eval loss 1.11, checkpoint at step 5
world size 1: no row is in two ranks' shares of a step: True
$ python trainer_transformers.py --resume ckpt-hf/checkpoint-5
rank 0: resumed after batch 9, the same rows as the first run: True
```

Several GPUs: `torchrun --nproc_per_node 4 trainer_transformers.py`.

## Causal language models

A batch of tokens has shape `(B, seq_len + 1)`. The inputs are all tokens but the last, and the targets all but the first:

```python
tokens = batch["tokens"]
inputs = tokens[:, :-1]
targets = tokens[:, 1:].masked_fill(batch["loss_mask"] == 0, -100)

out = model(
    input_ids=inputs,
    labels=targets,
    shift_labels=targets,
    position_ids=batch["position_ids"].long(),
    use_cache=False,
)
```

!!! warning "Pass `shift_labels` to Hugging Face models"
    A Hugging Face causal LM shifts its `labels` by one before it computes the loss. forebay's targets are already shifted,
    so `labels=targets` alone would train the model to predict two tokens ahead. `shift_labels` tells it that they are
    shifted. `labels` is still needed, because the model computes a loss only when it is given.

`shift_labels` works for models whose `forward` passes extra arguments on to their loss. That includes Llama, Qwen, Mistral
and most others in Transformers 4.57 and 5. Check the `forward` of the model you use.

For packed documents, attention must stay within each document. Transformers' SDPA and eager attention read the documents
from `position_ids`, but only without an attention mask and without a cache, hence `use_cache=False`. FlashAttention takes
`batch["cu_seqlens"]` instead.

The three scripts below train a small Llama from scratch on packed prompts and responses. Each checks its loss against a
cross-entropy computed separately. This script makes their data, `data/lm-tok`, and its tokenizer:

```python
--8<-- "snippets/make_toy_lm.py"
```

### A plain loop

The loss the model computes from `labels` and `shift_labels` equals the masked cross-entropy of the targets. The
script also checks that the packed documents train as they would apart: the summed loss of a packed batch equals
the summed loss of its documents run one at a time.

```python
--8<-- "snippets/trainer_causal_lm.py"
```

```text
loss 2.4985 = explicit cross-entropy 2.4985
summed loss of the packed documents: 209.878, the same as apart
loss after 100 steps: 0.045
```

### The Transformers `Trainer`

A `.map` function adds the keys that the `Trainer` reads: `input_ids`, and `labels` with -100 where a target does not
count.

`labels` matters for gradient accumulation. The `Trainer` counts the targets of all micro-batches and ranks in an optimizer
step, and divides the summed loss by that count. Without `labels`, it would give every micro-batch the same weight,
however many targets it has.

`compute_loss` passes the model only the arguments it knows, with `shift_labels` and `use_cache=False`. Resuming works as
for [any `Trainer`](#transformers-trainer).

```python
--8<-- "snippets/trainer_transformers_lm.py"
```

```text
Trainer and the explicit loss trained the same weights
resumed from step 2: the same weights as the run that was not interrupted
```

The script trains four optimizer steps of two micro-batches each. It checks that a plain loop gives the same weights, and
so does a run that resumes from step 2.

### TRL's `SFTTrainer`

`SFTTrainer` is a `Trainer` subclass, and the same keys serve it. Three settings differ:

- `SFTConfig(dataset_kwargs={"skip_prepare_dataset": True})` turns off TRL's tokenizing and packing, which forebay
  does. `SFTTrainer` still requires a `train_dataset`, so a one-row placeholder stands in.
- TRL's loss reads `labels` and accepts already shifted targets as `shift_labels`, which it scores without shifting.
  It divides the summed loss by `num_items_in_batch`, as the `Trainer` does.
- `SFTConfig` trains in bfloat16 by default; the script sets `bf16=False` to compare with a float32 reference.

TRL's GPU loss kernel needs compute capability 8.0 or higher, so on an older GPU the script trains on the CPU.

```python
--8<-- "snippets/trainer_trl.py"
```

```text
SFTTrainer and the explicit loss trained the same weights
```

## Keras 3

With the PyTorch backend, forebay's tensors are Keras's tensors. `fit` takes a generator, with
`steps_per_epoch` equal to forebay's epoch length. `fit` resumes only at an epoch's start
(`initial_epoch`), so the pipeline's position is saved at an epoch's end.

```python
--8<-- "snippets/trainer_keras.py"
```

```text
21 batches of 32, val accuracy 0.88
resumed after epoch 0: 14 more batches, the same rows as the first run: True
```

## JAX and Flax

`to_jax(device)` delivers each process's share of the global batch on its device, and
`jax.make_array_from_process_local_data` joins the shares into one global `jax.Array`, sharded over the
mesh's `data` axis. The mesh's axes are `Auto`: with explicit sharding, JAX cannot tell how a weight's
gradient, summed over the sharded batch, should be sharded. The checkpoint here is the model and optimizer
state as host arrays with `pipe.state_dict()`; with Orbax, save the pipeline's state dict next to the
arrays.

```python
--8<-- "snippets/trainer_jax.py"
```

```text
process 0: 20 batches of 32; resumed after batch 10, same rows: True
world size 1: no row is in two ranks' shares of a step: True
```

On several hosts, run the script on each with `--processes N --process-id i`, and the first host's address
in `jax.distributed.initialize`.

## How these are checked

The documentation's tests run every script as shown, and `python/tests/test_trainers.py` also runs the Lightning, Fabric,
Accelerate, `Trainer` and JAX scripts in two CPU processes. The tests check that no two ranks read the same row within a
step, and that resumed runs train on the rows of uninterrupted ones.

Resuming the `Trainer` is tested in one process only. With several CPU processes, it saves the optimizer state on a device
named `cpu:0`, which `torch.load` cannot restore. The language model scripts also run in one process.

| package | version tested |
|---|---|
| PyTorch | 2.14.1 |
| Lightning | 2.6.6 |
| Accelerate | 1.16.0 |
| Transformers | 4.57.6 |
| TRL | 1.20.0 |
| Keras | 3.16.0 |
| JAX | 0.12.1 |
| Flax | 0.12.12 |
| Optax | 0.2.9 |
