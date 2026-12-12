# Training frameworks

A forebay pipeline is not a `torch.utils.data.DataLoader`, and none of these frameworks needs one. Each section
below is a complete script that trains a small classifier on the toy images from
[Read your first batch](../getting-started/first-pipeline.md). Each script checks the two things that go
wrong when a loader is fitted into a framework. First, every rank reads its own share of each global
batch. Second, a run resumed from a mid-run checkpoint trains on the same samples as the run that was not
interrupted. forebay ships none of this code: each script shows the few lines a framework needs.

## What every framework needs

- **forebay shards, the framework does not.** Build the plan with the framework's world size and rank,
  `Plan(world_size=world_size, rank=rank)`. Turn off the framework's own sharding (Lightning's
  `use_distributed_sampler=False`), and do not pass the pipeline to a call that wraps DataLoaders
  (`fabric.setup_dataloaders`, `accelerator.prepare`).
- **Batches are already on the device.** `to_torch(device)` with the framework's device for this rank
  (`trainer.strategy.root_device`, `fabric.device`, `accelerator.device`, `TrainingArguments.device`).
  The framework's own move to the device then has nothing to do.
- **`Plan(global_batch_size=)` is the global batch**, over every rank: each rank gets `batch // world_size`.
- **The pipeline's position goes into the checkpoint, next to the weights.** `pipe.state_dict()` is the
  step the training loop has consumed, and `pipe.load_state_dict()` makes the pipeline continue from it.
  The same seed then gives the same samples and the same augmentation draws. Save at an optimizer step:
  a framework that fetches a gradient-accumulation group ahead has trained on all of it by then.
- **Evaluation is its own finite pipeline**, with `last=forebay.Last.PARTIAL` and `pipe.epoch(0)` for
  each pass over the set.
- **Trainers that take a data loader get [`forebay.Epochs`][forebay.Epochs].** It is the pipeline as a torch
  `DataLoader` looks to a trainer, with no trainer imported: each pass yields one epoch's batch dicts and moves to
  the next, `len()` is the epoch's steps, `set_epoch(e)` chooses the epoch, and `state_dict()` / `load_state_dict()` hold the epoch and position for checkpoints.
  `advance=False` keeps an evaluation set on one epoch. After a resume, `len()` is the whole epoch by default, as
  a `DataLoader`'s, which is what Lightning expects; `length=forebay.EpochLength.LEFT` makes it the steps left,
  which is what the Transformers `Trainer` runs. Its `repr()` shows the epoch's policy: the plan's `last`
  and the pipeline's `max_failures`.

| Framework | How batches go in | Where the position is saved | Several processes |
|---|---|---|---|
| [PyTorch Lightning](#pytorch-lightning) | a `forebay.Epochs` from the DataModule | Lightning's checkpoint, from `Epochs.state_dict` | `devices=N` |
| [Lightning Fabric](#lightning-fabric) | your loop over the pipeline | `fabric.save`, with `pipe.state_dict()` | `devices=N` |
| [Accelerate](#hugging-face-accelerate) | your loop over the pipeline | `accelerator.save_state`, as a registered object | `accelerate launch`, `torchrun` |
| [Transformers `Trainer`](#transformers-trainer) | `get_train_dataloader` returns a `forebay.Epochs` | a callback, next to each checkpoint | `torchrun` |
| [Causal language models](#causal-language-models) | a plain loop, the `Trainer` or TRL's `SFTTrainer`, with the targets mapped to `labels` | as above | as above |
| [Keras 3](#keras-3) | a generator for `fit` | a callback at an epoch's end | one process |
| [JAX and Flax](#jax-and-flax) | your loop; one global `jax.Array` per step | your checkpoint, with `pipe.state_dict()` | `jax.distributed` |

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

A token pipeline's `batch["tokens"]` is `(B, seq_len + 1)` and not shifted: the inputs are `tokens[:, :-1]` and the
next-token targets `tokens[:, 1:]` ([Language models](language-models.md#windows)). `batch["loss_mask"]` is aligned
with the targets, and `position_ids` and `cu_seqlens` with the inputs. A Hugging Face causal LM
(`AutoModelForCausalLM`) shifts the `labels` it is given by one before its loss, so forebay's targets need care:

| Call | What the model trains on |
|---|---|
| `input_ids=tokens[:, :-1], labels=tokens[:, 1:]` | the token two ahead: the targets are shifted twice |
| `input_ids=tokens[:, :-1], labels=tokens[:, :-1]` | the next token, but each sample's last target is dropped |
| `input_ids=tokens[:, :-1], labels=targets, shift_labels=targets` | the next token, every target: `shift_labels` tells the model they are shifted already |

`targets` is `tokens[:, 1:]` with -100 where `loss_mask` is 0. `shift_labels` reaches the loss of the models
whose `forward` passes its extra arguments on to their loss (Llama, Qwen, Mistral and most others in Transformers
4.57 and 5); read the installed model's `forward` before relying on it. `labels` is still needed, since the model
computes a loss only when it is given.

Packed documents (`DocumentPacking`) attend only within themselves when the model reads the documents from
`position_ids`. Transformers' SDPA and eager attention do so only when the call has no attention mask and no cache,
so pass `use_cache=False`. FlashAttention's variable-length kernels take `cu_seqlens` instead.

The three scripts below train a small Llama, built from a config so that nothing is downloaded, on packed prompt
and response records (`make_toy_lm.py`, which writes `data/lm-tok` and its tokenizer). Each checks its loss
against an explicit cross-entropy of the same targets.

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

A `.map` stage adds the keys the `Trainer` reads: `input_ids`, and `labels`, the targets with -100 where no loss
counts. The `Trainer` counts the `labels` that are not -100 in each optimizer step, over its micro-batches and
ranks, as `num_items_in_batch`, and divides the summed loss by that count. A batch without `labels` loses this, and
gradient accumulation then weights the micro-batches unequally. `compute_loss` hands the model its own keys only,
with `shift_labels` and `use_cache=False`, and leaves the normalisation to the `Trainer`. The rest is as in
[Transformers `Trainer`](#transformers-trainer): `forebay.Epochs(..., length=forebay.EpochLength.LEFT)`, the
callback that keeps the pipeline's position in each checkpoint, and `ignore_data_skip` or
`get_resumed_dataloader`.

The `Trainer` holds an optimizer step's micro-batches while it fetches the next step's, so the pipeline keeps
more batches out than its default 4: `forebay.tuning.Loader(max_batches_out=)` of twice
`gradient_accumulation_steps` plus 2.

The script trains four optimizer steps of two micro-batches each, then trains the same batches in a plain loop
with the explicit loss and checks that both give the same weights. It then resumes from the checkpoint at step 2
and checks that the resumed run ends with the same weights again.

```python
--8<-- "snippets/trainer_transformers_lm.py"
```

```text
Trainer and the explicit loss trained the same weights
resumed from step 2: the same weights as the run that was not interrupted
```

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

The documentation's tests run each script as shown. `python/tests/test_trainers.py` runs them as several
CPU processes: two Lightning and Fabric ranks, two Accelerate, `Trainer` and JAX processes, and Keras on
the CPU. It checks that the ranks share no row within a step and that each resumed run trains on the rows
of the uninterrupted one. The `Trainer` resume is checked in one process: the `Trainer` saves the optimizer
state of CPU processes on the device `cpu:0`, which `torch.load` cannot load back. The causal language model
scripts run in one process and check the weights they train against a plain loop with an explicit cross-entropy. The versions checked are
PyTorch 2.14.1, Lightning 2.6.6, Accelerate 1.16.0, Transformers 4.57.6, TRL 1.20.0, Keras 3.16.0, JAX 0.12.1, Flax
0.12.12 and Optax 0.2.9.
