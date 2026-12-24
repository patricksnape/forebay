# Training frameworks

If you already train with a framework, keep its model, optimiser and training
loop. Give Forebay the rank and device for each process, then decide how the
trainer will request batches and save its place.

For a loop you write yourself, start with [A complete training loop](../examples/train.md).
For text, go to [Causal language models](#causal-language-models).

## What every framework needs

Suppose you train on two GPUs with 32 images per step. Set `global_batch_size=32`
on both processes. Each receives 16 images. If the trainer splits the data again,
you can lose samples. [Multi-GPU](multi-gpu.md#see-which-images-each-rank-gets)
shows how to verify the split on a CPU.

| Framework | How to pass batches | Where to save the position |
|---|---|---|
| [PyTorch Lightning](#pytorch-lightning) | Return `forebay.Epochs` from a DataModule | Lightning checkpoint |
| [Lightning Fabric](#lightning-fabric) | Iterate over the pipeline | `fabric.save` |
| [Hugging Face Accelerate](#hugging-face-accelerate) | Iterate over the pipeline | `accelerator.save_state` |
| [Transformers](#transformers-trainer) | Return `forebay.Epochs` from the trainer's loader methods | Callback beside each checkpoint |
| [Keras 3](#keras-3) | Pass a generator to `fit` | Callback at the end of each epoch |
| [JAX and Flax](#jax-and-flax) | Combine the batches into a sharded array | Alongside the model and optimiser state |

### Connect a PyTorch trainer

1. Pass the framework's `world_size` and `rank` to `forebay.Plan`.
2. Pass its device to `.to_torch()`. Let Forebay divide each batch once.
3. If the trainer expects a loader with a length, wrap the pipeline in
   [`forebay.Epochs`][forebay.Epochs]. For a loop you control, `pipe.epoch(e)`
   gives you one pass through epoch `e`.
4. Save the pipeline state after an optimiser step. If you accumulate gradients,
   saving between steps can advance the data past batches whose gradients
   you have yet to apply.

| Framework | Rank and world size | Device | How to avoid splitting twice |
|---|---|---|---|
| Lightning | `trainer.global_rank`, `trainer.world_size` | `trainer.strategy.root_device` | Set `use_distributed_sampler=False`. |
| Fabric | `fabric.global_rank`, `fabric.world_size` | `fabric.device` | Skip `fabric.setup_dataloaders`. |
| Accelerate | `accelerator.process_index`, `accelerator.num_processes` | `accelerator.device` | Leave the pipeline out of `accelerator.prepare`. |
| Transformers | `args.process_index`, `args.world_size` | `args.device` | Override `get_train_dataloader`. |

For validation, set `shuffle=forebay.Shuffle.NONE`. The last batch is then a short one, and every sample counts once.
Use `forebay.Epochs(val_pipe, advance=False)` to repeat the same validation
pass after each training epoch.

### Run the image examples

Create `data/images` with [Read your first batch](../getting-started/first-pipeline.md).
Choose your framework below, expand the script and save it under the name
shown. Run it from the directory that contains `data/`. The examples create
indexes and checkpoints there, so use a fresh directory for a new experiment.

Each example uses a global training batch of 32. Check the row numbers after
a restart. The reported losses and accuracies can vary with the device.

## PyTorch Lightning

Build the pipelines in the DataModule's `setup` method, where Lightning knows
its rank and device. Wrap each pipeline in `forebay.Epochs`. Lightning saves
the loader's `state_dict()` and calls `load_state_dict()` on restart. It expects
`len(loader)` to give the length of the whole epoch, the default for `Epochs`.

Run `python trainer_lightning.py` on one GPU. Add `--devices 4` for four GPUs
or `--devices 2 --cpu` to check the split using two CPU processes.

<details markdown="1">
<summary>Show trainer_lightning.py</summary>

```python
--8<-- "snippets/trainer_lightning.py"
```

</details>

```text
rank 0: 18 batches of 32, val acc 0.53
rank 0: resumed after batch 9, the same rows as the first run: True
world size 1: no row is in two ranks' shares of a step: True
```

Why does the checkpoint at optimiser step 5 come after nine batches? With
`accumulate_grad_batches=2`, the first six batches give three updates. Lightning
also applies an update for the seventh and final batch of the epoch. The first
two batches of the next epoch bring the total to five updates.

## Lightning Fabric

Fabric lets you write the loop. Iterate over the pipeline directly and include
`pipe.state_dict()` in the dictionary you pass to `fabric.save`. Fabric rebuilds
dataclasses when saving, so passing the frozen `Pipeline` object itself can fail.

Run `python trainer_fabric.py`. Add `--devices 2 --cpu` to try two processes.

<details markdown="1">
<summary>Show trainer_fabric.py</summary>

```python
--8<-- "snippets/trainer_fabric.py"
```

</details>

```text
rank 0: 20 batches of 32; resumed at batch 10, same rows: True
world size 1: no row is in two ranks' shares of a step: True
```

## Hugging Face Accelerate

Pass the model and optimiser to `accelerator.prepare`. Register the pipeline
with `accelerator.register_for_checkpointing(pipe)` so that `save_state` and
`load_state` include its position.

Use a fresh process for the restart. The accelerator retains the objects
you register with it. The first command saves the checkpoint and the second
compares the remaining rows with the original run.

```bash
python trainer_accelerate.py --cpu
python trainer_accelerate.py --cpu --resume ckpt-accelerate/step5
```

<details markdown="1">
<summary>Show trainer_accelerate.py</summary>

```python
--8<-- "snippets/trainer_accelerate.py"
```

</details>

```text
rank 0: 20 batches of 32, state saved at optimizer step 5 (batch 10)
world size 1: no row is in two ranks' shares of a step: True
rank 0: resumed at batch 10, the same rows as the first run: True
```

For several GPUs, launch the same script with `torchrun` or
`accelerate launch --multi_gpu --num_processes 4 trainer_accelerate.py`.

## Transformers `Trainer`

Override `get_train_dataloader` and `get_eval_dataloader` to return the
Forebay loaders. In `compute_loss`, read the images and labels from the batch
dictionary. Set `label_names=["label"]` so evaluation calls `compute_loss`,
and supply the validation pipeline as `eval_dataset`.

A callback saves the loader state beside the model checkpoint. On restart the
trainer measures the full epoch before the callback restores that state.
Afterwards it expects `len(loader)` to count only the remaining batches.
Use `forebay.Epochs(pipe, length=forebay.EpochLength.LEFT)`.

The restored pipeline already points at the next batch. To keep the trainer
from advancing it again, the script checks which interface is available.

- With `get_resumed_dataloader`, the subclass checks the trainer's batch count
  against the pipeline's position and returns the restored loader. This keeps
  the trainer's gradient accumulation aligned with the epoch.
- With older releases that lack this method, it sets `ignore_data_skip=True`.

Try a restart in a single process.

```bash
python trainer_transformers.py --cpu
python trainer_transformers.py --cpu --resume ckpt-hf/checkpoint-5
```

<details markdown="1">
<summary>Show trainer_transformers.py</summary>

```python
--8<-- "snippets/trainer_transformers.py"
```

</details>

```text
rank 0: 18 batches of 32, eval loss 1.10, checkpoint at step 5
world size 1: no row is in two ranks' shares of a step: True
rank 0: resumed after batch 9, the same rows as the first run: True
```

Use `torchrun --nproc-per-node=4 trainer_transformers.py` to check that four
GPUs receive distinct samples.

## Causal language models

For next-token prediction, the target at each position is the next token
in the sequence. Forebay supplies `seq_len + 1` tokens per row. The
[language model guide](language-models.md#supervised-fine-tuning) illustrates
how a loss mask selects the response.

### Shift the targets once

The following excerpt assumes a model that accepts `shift_labels` and a batch
with `loss_mask` and `position_ids`. The input slice drops the last token.
The target slice drops the first token and replaces ignored targets with `-100`.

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

A Hugging Face causal model normally shifts `labels` internally. If you give
it these targets as `labels` alone, it can learn to predict two tokens ahead.
Pass `shift_labels=targets` to use the existing shift and `labels=targets` to
request a loss. Check that your model forwards `shift_labels` to its loss
function.

When you pack several documents together, also check attention at document
boundaries. The Transformers examples use `position_ids` without an attention
mask or a cache (`use_cache=False`) for SDPA or eager attention. For a
variable-length FlashAttention kernel, use [`cu_seqlens`](language-models.md#document-boundaries).

### Prepare the example data

Run `python make_toy_lm.py` once in a fresh directory. It creates
`data/lm-tok` and `data/lm-tokenizer.json` from short questions and answers.
The next three scripts train a small Llama model from scratch using those files.

<details markdown="1">
<summary>Show make_toy_lm.py</summary>

```python
--8<-- "snippets/make_toy_lm.py"
```

</details>

### A plain loop

Run `python trainer_causal_lm.py` on a CUDA GPU. The script checks the model's
loss against a masked cross-entropy calculation. It then compares the summed
loss for packed documents with the sum for documents processed separately.

<details markdown="1">
<summary>Show trainer_causal_lm.py</summary>

```python
--8<-- "snippets/trainer_causal_lm.py"
```

</details>

```text
loss 2.4985 = explicit cross-entropy 2.4985
summed loss of the packed documents: 209.878, the same as apart
loss after 100 steps: 0.045
```

### The Transformers `Trainer`

Use `.map` to supply `input_ids` and `labels`. Set ignored targets to `-100`.
When accumulating gradients, the trainer uses `labels` to count supervised
targets across the micro-batches and ranks in each optimiser step. Dividing
the summed loss by that count gives every supervised token equal weight.

Run `python trainer_transformers_lm.py`. The script takes four optimiser
steps of two micro-batches each. It compares the final weights with a plain
loop and with a run [resumed from a checkpoint](#transformers-trainer).

<details markdown="1">
<summary>Show trainer_transformers_lm.py</summary>

```python
--8<-- "snippets/trainer_transformers_lm.py"
```

</details>

```text
Trainer and the explicit loss trained the same weights
resumed from step 2: the same weights as the run that was not interrupted
```

### TRL's `SFTTrainer`

Forebay already tokenised and packed the documents. Set
`SFTConfig(dataset_kwargs={"skip_prepare_dataset": True})` to skip TRL's
preparation and supply a one-row placeholder for the required `train_dataset`.

TRL uses `labels` and `shift_labels` and divides the summed loss by
`num_items_in_batch`. The script sets `bf16=False` for comparison with a
float32 reference. Run `python trainer_trl.py`. The script selects the CPU
if the GPU lacks the compute capability needed by TRL's loss kernel.

<details markdown="1">
<summary>Show trainer_trl.py</summary>

```python
--8<-- "snippets/trainer_trl.py"
```

</details>

```text
SFTTrainer and the explicit loss trained the same weights
```

## Keras 3

Use the PyTorch backend so that Keras can consume the tensors directly.
Pass `fit` a generator and set `steps_per_epoch` to the length of a Forebay
epoch. The script saves the pipeline position at an epoch boundary because
`initial_epoch` restarts training at the beginning of an epoch.

Run `python trainer_keras.py`. After restarting at epoch 1, the script
compares the last two epochs with the original three-epoch run.

<details markdown="1">
<summary>Show trainer_keras.py</summary>

```python
--8<-- "snippets/trainer_keras.py"
```

</details>

```text
21 batches of 32, val accuracy 0.88
resumed after epoch 0: 14 more batches, the same rows as the first run: True
```

## JAX and Flax

`to_jax(device)` delivers each process's share of the batch.
`jax.make_array_from_process_local_data` combines those shares into a global
`jax.Array` distributed over the mesh's `data` axis. The example uses `Auto`
mesh axes so JAX can choose how to distribute the gradients.

Run `python trainer_jax.py --cpu` for one process. To try two on the same
machine, run the script in separate terminals with `--cpu --processes 2` and
a different `--process-id` (0 or 1) in each. For several hosts, replace
`localhost` in `jax.distributed.initialize` with the first host's address.

<details markdown="1">
<summary>Show trainer_jax.py</summary>

```python
--8<-- "snippets/trainer_jax.py"
```

</details>

```text
process 0: 20 batches of 32; resumed after batch 10, same rows: True
world size 1: no row is in two ranks' shares of a step: True
```

The checkpoint stores the model and optimiser as host arrays alongside
`pipe.state_dict()`. With Orbax, save the same pipeline state alongside the
arrays.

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
