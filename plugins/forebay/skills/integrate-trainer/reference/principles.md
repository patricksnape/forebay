# Rules for frameworks beyond the tested examples

The docs have no example script for most of the frameworks below; the language-model and TRL sections point at the
examples that exist and give the rules behind them. The rules in SKILL.md section 2 hold for all of them.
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

The docs have tested examples for a plain loop, the Transformers `Trainer` and TRL's `SFTTrainer`, each checked
against an explicit cross-entropy of the same targets: [frameworks.md, "Causal language
models"](frameworks.md#causal-language-models). Copy from them. The rules behind them, for a loop or trainer they do
not cover:

- A Hugging Face causal LM (`AutoModelForCausalLM`) shifts `labels` itself: its loss pads `labels` with -100 on the
  right and compares position `i`'s logits with `labels[:, i + 1]`. `model(input_ids=tokens[:, :-1],
  labels=tokens[:, 1:])` shifts forebay's targets twice, and the model learns to predict two tokens ahead.
  `labels=tokens[:, :-1]` is consistent but drops each sample's last target.
- The exact call passes the targets already shifted, as `shift_labels`, with `labels=` set so that the model computes
  a loss: `labels = tokens[:, 1:].masked_fill(loss_mask == 0, -100)`, then `model(input_ids=tokens[:, :-1],
  labels=labels, shift_labels=labels, ...)`. This holds for models whose `forward` passes extra arguments on to their
  loss (Llama, Qwen, Mistral and most others in Transformers 4.57 and 5.x); read the installed model's `forward`.
  For a model that does not, compute the loss from the logits against `tokens[:, 1:]`, weighted by the loss mask.
- Packed batches (`DocumentPacking`) need the model's attention to stay within documents. Pass `position_ids`
  (`.long()`) with `use_cache=False`: Transformers' SDPA and eager attention read the documents from
  `position_ids` only when the call has no attention mask and no cache. A FlashAttention variable-length path takes
  `cu_seqlens` instead.

**Normalising the loss.** With a loss mask, gradient accumulation and several ranks, a mean per micro-batch
weights the micro-batches unequally. Divide the summed loss by the number of counted targets in the whole
optimizer step, over all micro-batches and ranks. The Transformers `Trainer` (and TRL's trainers) do this when the
batch has a `labels` key: they count `labels != -100` into `num_items_in_batch`. A forebay batch has no `labels`, so
a `.map` stage adds them (the tested `Trainer` example), or a `compute_loss` override must normalise itself. The
`Trainer` holds an optimizer step's micro-batches while it fetches the next step's: give the pipeline
`forebay.tuning.Loader(max_batches_out=2 * gradient_accumulation_steps + 2)`.

**Evaluation (perplexity).** Use `last=forebay.Last.PARTIAL` and `shuffle=forebay.Shuffle.NONE`. Sum the loss and
the target count (or the mask's sum) over ranks before dividing. The guide's "Evaluation" section has a tested
example.

## TRL

TRL's trainers (`SFTTrainer`, `DPOTrainer`, ...) are subclasses of the Transformers `Trainer`. `SFTTrainer` has a
tested example ([frameworks.md, "TRL's `SFTTrainer`"](frameworks.md#trls-sfttrainer)), checked in TRL 1.20:

- TRL prepares (tokenizes, packs) the dataset it is given in `__init__`. With forebay doing the tokenizing and
  packing (`forebay.index.tokenize(prompt=)`, `DocumentPacking`), that work is wasted and its output unused.
  `SFTConfig(dataset_kwargs={"skip_prepare_dataset": True})` turns it off. `SFTTrainer` still requires a
  `train_dataset`: a one-row `datasets.Dataset` stands in.
- TRL's `compute_loss` reads `inputs["labels"]` and passes every input key to the model. A `compute_loss` override
  hands it `input_ids`, `position_ids`, `labels` and `shift_labels`; TRL scores `shift_labels` without shifting
  them again.
- `SFTConfig` trains in bfloat16 by default, and TRL's GPU loss kernel needs compute capability 8.0 or higher.
- `zoo/sft_trl` in forebay's repository checks that forebay's packed samples match TRL's (completion masks,
  position ids, cu_seqlens; https://forebay.readthedocs.io/en/latest/examples/sft_trl/).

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
