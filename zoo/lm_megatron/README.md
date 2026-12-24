# Language-model pretraining: Megatron-Core's `GPTDataset` on TinyStories

## Original loader

[Megatron-Core](https://github.com/NVIDIA/Megatron-LM)'s GPT pretraining data
(`megatron/core/datasets/gpt_dataset.py`), built as Megatron-LM's `pretrain_gpt.py` builds it
(`reference.py`: `GPTDataset` through `BlendedMegatronDatasetBuilder`, megatron-core 0.20). Each epoch shuffles
the documents of the `.bin` / `.idx` shard, concatenates them, cuts samples of `sequence_length + 1` ids and
shuffles the samples. With `--reset-position-ids --eod-mask-loss` a sample's positions restart after each
end-of-document id and the loss is 0 where the input is that id; `--no-create-attention-mask-in-dataloader` leaves
the attention mask to the kernel. A torch DataLoader batches the samples.

## Forebay pipeline

The same shard, read in place, and `forebay.Plan(units=forebay.TokenWindows(1024))` with
`forebay.Tokens(loss_mask=True, documents=forebay.Documents(position_ids=True, eos=50256))`. The documents' ends come from the `.idx` and from the
end-of-text id; `forebay_loader.megatron_batch` names the batch's views as Megatron does (`tokens`, `labels`,
`loss_mask`, `position_ids`).

## Data

The TinyStories shard that `zoo/lm_nanogpt/prepare.py` writes (541,469,600 GPT-2 ids).

## Check

`python zoo/lm_megatron/check.py OUT`:

| | Megatron | Forebay |
|---|---|---|
| position ids | `_get_ltor_masks_and_position_ids` (reset after each end-of-document id) | equal for every window, Megatron's function run on Forebay's inputs (1,600 windows, 8,237 resets) |
| loss mask | `eod_mask_loss` | equal |
| an epoch | every id of the corpus once (TV 8e-7 to the corpus's counts) | every id once (TV 0) |

## Throughput

`python zoo/lm_megatron/bench.py OUT`, B 8 x 1024 with position ids and loss mask, to the GPU, warm
(Ryzen 5 3600, RTX 2060 SUPER):

| Megatron `GPTDataset` (12 workers) | Forebay as-is |
|---|---|
| 6,188/s | 20,894/s (x3.4) |

## Differences

- Megatron shuffles the documents before it cuts samples, so a sample's neighbouring documents change each epoch. Forebay
  cuts windows from the stream as stored and shuffles the windows.
- `forebay.Tokens(loss_mask=True)` needs no mask files: it counts every target without them, and with `Documents(eos=)`
  gives 0 where the input is the end-of-document id, as `--eod-mask-loss` does.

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
