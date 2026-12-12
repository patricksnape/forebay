# Frameworks without a tested example

The docs have no example script for the frameworks below. The rules in SKILL.md section 2 hold for all of them.
This file says where each rule lands, and which parts of the framework to read in the user's codebase before
changing it. Trainer internals change between versions, so confirm every hook named here in the installed version
(`python -c "import trl; print(trl.__version__)"`, then read the source) before relying on it. The checks in
[checks.md](checks.md) are what make an integration without an example trustworthy. Run all of them.

## Language models and Hugging Face causal LMs

What forebay delivers (the language-models guide,
https://forebay.readthedocs.io/en/latest/guides/language-models/):

- `batch["tokens"]` is `(B, seq_len + 1)`, int64 unless `.tokens(dtype=)` says otherwise. The inputs are
  `tokens[:, :-1]` and the next-token targets are `tokens[:, 1:]`. Both are views of one tensor, and neither is
  shifted for you.
- `batch["loss_mask"]` (with `loss_mask=True`) is float32 `(B, seq_len)`, aligned with the **targets**
  `tokens[:, 1:]`.
- `position_ids`, `segment_ids` and `cu_seqlens` / `max_seqlen` (with `documents=forebay.Documents(...)`) describe
  the **inputs** `tokens[:, :-1]`.

A Hugging Face causal LM (`AutoModelForCausalLM`) shifts `labels` itself. Its loss pads `labels` with -100 on the
right and then compares position `i`'s logits with `labels[:, i + 1]`. Two ways to get this wrong:

- `model(input_ids=tokens[:, :-1], labels=tokens[:, 1:])`, or any variant that hands forebay's targets to the
  model as `labels`, shifts them twice. The model then learns to predict two tokens ahead.
- `model(input_ids=tokens[:, :-1], labels=tokens[:, :-1])` is consistent but drops each window's last target
  (`tokens[:, -1]`), which the model's shift replaces with -100. That loses one target in `seq_len`. A loss mask
  must then be shifted to match.

The exact way is to compute the loss from the logits, as the docs' evaluation example does:

```python
t = batch["tokens"]
extra = {"position_ids": batch["position_ids"].long()} if "position_ids" in batch else {}
logits = model(input_ids=t[:, :-1], **extra).logits
targets = t[:, 1:]
loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), targets.flatten(), reduction="none")
mask = batch["loss_mask"].flatten() if "loss_mask" in batch else torch.ones_like(loss)
loss = (loss * mask).sum() / mask.sum()            # see below for gradient accumulation and several ranks
```

Some Hugging Face models pass extra forward arguments on to their loss function, which accepts already-shifted
targets as `shift_labels=` (Llama in Transformers 4.57 and 5.x does). Use that only after reading the model's
`forward` in the installed version, and still pass `labels=`, because the model computes a loss only when it is
given. Packed batches (`DocumentPacking`) also need the model's attention to respect the segments: pass
`position_ids`, or `cu_seqlens` to a FlashAttention variable-length path, as the model supports.

**Normalising the loss.** With a loss mask, gradient accumulation and several ranks, a mean per micro-batch
weights the micro-batches unequally. Divide the summed loss by the number of counted targets in the whole
optimizer step, over all micro-batches and ranks. The Transformers `Trainer` does this itself only when the batch
has a `labels` key (it counts `labels != -100` into `num_items_in_batch`). A forebay batch has none, so a
`compute_loss` override must do it.

**Evaluation (perplexity).** Use `last=forebay.Last.PARTIAL` and `shuffle=forebay.Shuffle.NONE`. Sum the loss and
the target count (or the mask's sum) over ranks before dividing. The guide's "Evaluation" section has a tested
example.

## TRL

TRL's trainers (`SFTTrainer`, `DPOTrainer`, ...) are subclasses of the Transformers `Trainer`. The `Trainer`
example in [frameworks.md](frameworks.md#transformers-trainer) carries over: the `get_train_dataloader` /
`get_eval_dataloader` overrides, `forebay.Epochs(..., length=forebay.EpochLength.LEFT)`, the checkpoint callback,
and `ignore_data_skip` or `get_resumed_dataloader`. On top of that:

- TRL prepares (tokenizes, packs) the dataset it is given in `__init__`. With forebay doing the tokenizing and
  packing (`forebay.index.tokenize(prompt=)`, `DocumentPacking`), that work is wasted and its output unused.
  `SFTConfig(dataset_kwargs={"skip_prepare_dataset": True})` turns it off in TRL 1.20; check the installed version.
- TRL's `compute_loss` reads `inputs["labels"]` (and, for some options, `position_ids` and `attention_mask`) and
  logs extra metrics from them. Either override `compute_loss` with the loss above, or add a `.map` stage that
  builds the keys TRL's collator would have produced. Then check the shift: TRL's `labels` are unshifted, aligned
  with `input_ids`, with -100 where no loss counts.
- `zoo/sft_trl` in forebay's repository checks that forebay's packed samples match TRL's (completion masks,
  position ids, cu_seqlens; https://forebay.readthedocs.io/en/latest/examples/sft_trl/). It compares the data, not a
  training run through `SFTTrainer`.

Preference trainers (DPO and others) take pairs of sequences per sample in their own formats. The docs cover none
of them. Say so, and integrate only after confirming the batch format against TRL's collator for that trainer.

## FSDP and DeepSpeed

Both shard the model, not the data. Every FSDP or ZeRO rank is a data-parallel rank and reads its own share, so
the data side is the DDP loop in [training-loop.md](training-loop.md). Two exceptions:

- Hybrid sharding or a device mesh with tensor, pipeline or context dimensions: take the plan's layout along the
  data dimensions only, with `forebay.data_parallel(mesh, [...])`.
- DeepSpeed builds its own `DataLoader` with a `DistributedSampler` when `deepspeed.initialize(training_data=...)`
  is given one. Do not pass `training_data`. DeepSpeed's `train_batch_size` is
  `train_micro_batch_size_per_gpu * gradient_accumulation_steps * world_size`. forebay's `global_batch_size` is
  `train_micro_batch_size_per_gpu * world_size`, one micro-batch over all ranks. Save the pipeline's state with
  `engine.save_checkpoint(dir, client_state={"data": pipe.state_dict()})`, and restore it from the client state
  that `engine.load_checkpoint` returns.

## torchtitan and other DeviceMesh loops

The documented rule (the multi-GPU guide's "Model-parallel meshes",
https://forebay.readthedocs.io/en/latest/guides/multi-gpu/#model-parallel-meshes) covers the data layout. Ranks
that differ only along tensor, pipeline or context dimensions read the same data, so the plan gets
`size, rank = forebay.data_parallel(mesh, ["dp_replicate", "dp_shard"])`, with the mesh's own data dimension names.
The tested example (`docs/snippets/multigpu_mesh.py`) runs a 2 x 2 mesh on the CPU.

In the codebase, find:

- where the trainer builds its data loader, and the data-parallel size and rank it passes. Use the same values for
  `Plan(world_size=, rank=)`. Tokenization and packing move into the forebay pipeline (`.tokens(...)`).
- what object the checkpointer saves as the data loader's state. It expects `state_dict` / `load_state_dict`, which
  a pipeline has. If it saves a state per data-parallel rank, that works, because each rank's state resumes its
  own share.
- whether the step reads `input` / `labels` or similar keys. Map forebay's keys at the step, following the
  language-model rules above.
- whether pipeline-parallel stages other than the first read data at all. Stages that do not read data need no
  pipeline.

## Megatron-LM

`zoo/lm_megatron` (https://forebay.readthedocs.io/en/latest/examples/lm_megatron/) shows the batch in Megatron's
keys: `tokens = t[:, :-1]`, `labels = t[:, 1:]`, `loss_mask` and `position_ids`. Megatron's loss does **not**
shift, so these are right as they are. The zoo entry compares the data with Megatron-Core's `GPTDataset`. It does
not run Megatron's training loop.

In Megatron-LM's training loop (checked against megatron-core 0.20.1's `megatron.training`):

- `--dataloader-type external` passes whatever the datasets provider returns straight through as the data
  iterators. Return an iterator over the forebay pipeline's batches mapped to Megatron's keys.
- Megatron's `get_batch` reads on tensor-parallel rank 0 and broadcasts to the other TP ranks. Build the pipeline
  on the processes that read, with the data-parallel layout from `megatron.core.parallel_state`
  (`get_data_parallel_world_size()`, `get_data_parallel_rank()`). Pipeline stages that receive no data need none.
- Megatron's `--global-batch-size` is an optimizer step: `micro_batch_size * data_parallel_size *
  num_microbatches`. forebay's `global_batch_size` is one micro-batch over the data-parallel ranks,
  `micro_batch_size * data_parallel_size`, and an iteration consumes `num_microbatches` forebay steps.
- Megatron's checkpoint keeps `iteration` and `consumed_train_samples`, not an external loader's state. Either add
  `pipe.state_dict()` to the checkpoint, or resume with `pipe.steps(start_step=consumed_train_samples //
  (micro_batch_size * data_parallel_size))`. The step resume is exact only when no read failed before the
  checkpoint (`batch["failures"] == 0` throughout).
- Validation runs a fixed number of iterations (`--eval-iters`). For a full pass, use a `Last.PARTIAL` plan and
  count its steps with `pipe.steps_per_epoch(0)`.

## A trainer that only saves a step count

Some loops checkpoint the model and the step number and nothing else. `pipe.steps(start_step=step)` restarts the
stream at a global step with the same samples and draws. It matches the uninterrupted run exactly only when no
read failed, because a skipped item moves every later position. Prefer adding `pipe.state_dict()` to the
checkpoint, and say in the report which one the integration does.
