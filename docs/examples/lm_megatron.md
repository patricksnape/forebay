# Pretrain a language model with Megatron samples { #language-model-pretraining-megatron-cores-gpt-samples }

If you have tokenized a corpus for Megatron-LM, you have a `.bin` file of token IDs and an
`.idx` file that says where each document starts. This example trains from the same two
files and gives the batch that Megatron's `GPTDataset` gives, with positions and a loss
mask that respect the document boundaries.

## What the original loader does { #what-the-canonical-loader-does }

`reference.py` builds Megatron-Core's `GPTDataset` as Megatron-LM's `pretrain_gpt.py`
does. For each epoch it

1. shuffles the documents and joins them end to end;
2. cuts samples of `sequence_length + 1` IDs;
3. shuffles the samples.

An end-of-document ID separates the documents. With `--reset-position-ids`, positions
start again from 0 after it. With `--eod-mask-loss`, the loss is 0 where the input is that
ID. A torch `DataLoader` batches the samples.

## The Forebay pipeline

```python
--8<-- "zoo/lm_megatron/forebay_loader.py"
```

[`forebay.index.tokens`][forebay.index.tokens] indexes the Megatron files where they are,
including the `.idx`. The plan cuts the stream into windows of `seq` inputs plus one ID
for the last target.

[`Documents(position_ids=True, eos=50256)`][forebay.Documents] gives the position of each
ID in its own document. `loss_mask=True` gives 0 where the input is the end-of-document
ID, 50256 for GPT-2.

`megatron_batch` renames the results to Megatron's keys, `tokens`, `labels`, `loss_mask`
and `position_ids`. The inputs and labels are two views of the same tensor, shifted by one
ID.

## Checked against the original loader { #checked-against-the-canonical-loader }

`python zoo/lm_megatron/check.py OUT` runs the check on TinyStories, in the files that
`zoo/lm_nanogpt/prepare.py` writes.

| | Megatron | Forebay |
|---|---|---|
| position ids | reset after each end-of-document id | equal for every window: Megatron's own function on Forebay's inputs (1,600 windows, 8,237 resets) |
| loss mask | `--eod-mask-loss` | equal |
| an epoch | every id of the corpus once | every id once |

## Throughput

The workload is batches of 8 x 1,024 IDs with position IDs and the loss mask, delivered to
the GPU. The machine had a Ryzen 5 3600 and an RTX 2060 SUPER, and the data was in the
page cache. To reproduce, run `python zoo/lm_megatron/bench.py OUT`.

| Megatron `GPTDataset` (12 workers) | Forebay as-is |
|---|---|
| 6,188/s | 20,894/s (x3.4) |

## Caveats

Megatron shuffles the documents before it cuts samples, so a document has different
neighbours in each epoch. Forebay cuts windows from the stream in its stored order and
shuffles the windows.

## Upstream
[NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM/tree/f7aa73b2d9cdda75421be7067d221a5cb90e0f43) at commit `f7aa73b2d9cdda75421be7067d221a5cb90e0f43` (core_v0.20.1, installed).

- The "upstream default" row runs Megatron-Core's dataset builder, imported.
- Upstream's own machine settings: 2 workers, persistent, `pin_memory=True`. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| dataset, `__getitem__` | [`megatron/core/datasets/gpt_dataset.py`, line 265](https://github.com/NVIDIA/Megatron-LM/blob/f7aa73b2d9cdda75421be7067d221a5cb90e0f43/megatron/core/datasets/gpt_dataset.py#L265-L386) |
| masks and positions | [`megatron/core/datasets/gpt_dataset.py`, line 800](https://github.com/NVIDIA/Megatron-LM/blob/f7aa73b2d9cdda75421be7067d221a5cb90e0f43/megatron/core/datasets/gpt_dataset.py#L800-L874) |
| `DataLoader` | [`megatron/training/datasets/data_samplers.py`, line 125](https://github.com/NVIDIA/Megatron-LM/blob/f7aa73b2d9cdda75421be7067d221a5cb90e0f43/megatron/training/datasets/data_samplers.py#L125-L134) |
| workers | [`megatron/training/arguments.py`, line 3314](https://github.com/NVIDIA/Megatron-LM/blob/f7aa73b2d9cdda75421be7067d221a5cb90e0f43/megatron/training/arguments.py#L3314-L3315) |

Where our loader differs from upstream's:

- consecutive samples of the shuffled index, as its sampler gives one rank
