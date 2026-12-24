# Supervised fine-tuning: TRL's packed SFT on trl-lib/tldr

## Original loader

[TRL](https://github.com/huggingface/trl)'s `SFTTrainer` (trl 1.20; `reference.py`) with
`packing=True` (`packing_strategy="bfd"`), `padding_free=True` and `completion_only_loss=True`, as its SFT recipes
train. It appends the end-of-sequence token to each completion, tokenizes the prompt and the prompt + completion
and marks the completion where the two diverge (`sft_trainer.py`, `tokenize_fn`), then packs the records best fit
decreasing over each `map` batch of 1,000 (`trl.data_utils.pack_dataset`; a record longer than `max_length` is cut
to it). Its collator concatenates a batch's packed rows into one row, with position ids that restart in each
record and labels of -100 outside the completions.

## Forebay pipeline

`forebay.ingest.tokenize(prompt="prompt", column="completion", eos=50256)` tokenizes the records once
into a Megatron shard with a loss mask beside it (the completion and its end id count), and
`forebay.Plan(units=forebay.TokenWindows(1023, packing=forebay.DocumentPacking(pad_id=50256)))` with
`forebay.Tokens(loss_mask=True, documents=forebay.Documents(cu_seqlens=True, position_ids=True))` packs whole records into samples of 1,024 ids,
best fit decreasing, over pools of 1,000 records (`Blocks(10, 100)`) or the whole epoch (`Shuffle.GLOBAL`).

## Data

[trl-lib/tldr](https://huggingface.co/datasets/trl-lib/tldr) (the `train` split: 116,722 prompt /
completion records) and GPT-2's tokenizer ([openai-community/gpt2](https://huggingface.co/openai-community/gpt2)).
`python zoo/sft_trl/prepare.py TLDR_DIR GPT2_DIR OUT` tokenizes them in 12 s (Ryzen 5 3600); TRL's own preparation
(tokenize and pack, 6 processes, cached by `datasets` after) takes 36 s.

## Check

`python zoo/sft_trl/check.py TLDR_DIR GPT2_DIR OUT`:

| | TRL | Forebay |
|---|---|---|
| a record's ids | prompt + completion + eos, tokenized as one string | prompt and completion tokenized apart: the same ids for all 5,000 records compared, which decode to TRL's text |
| completion mask | 0 over the prompt, 1 over the completion and eos | equal for all 5,000 |
| an epoch | every record once, cut to `max_length` (44,076,643 ids) | every record whole, in one sample (116,722 records; 54 are duplicates in the dataset) |
| samples per epoch | 45,131 | 45,134 with pools of 1,000 records; 45,024 packing the whole epoch |

## Throughput

`python zoo/sft_trl/bench.py TLDR_DIR GPT2_DIR OUT`, 8 packed samples of up to 1,024 ids per batch,
ids, loss mask and position ids to the GPU, warm (Ryzen 5 3600, RTX 2060 SUPER):

| TRL `SFTTrainer` dataloader (8 workers) | Forebay (pools of 1,000) | Forebay (whole epoch) |
|---|---|---|
| 5,047/s | 19,454/s (x3.9) | 15,504/s (x3.1) |

## Differences

- TRL's collator concatenates a batch's packed rows into one row (padding-free), so it computes on no padding. Forebay
  pads each sample to `max_length`: 4.6% of the ids on tldr (44.1 million ids in 45,134 samples of 1,024), which the
  loss mask leaves out.
- TRL tokenizes prompt + completion as one string, so tokens can merge across the boundary (TRL warns when they do).
  Forebay tokenizes them apart, as a model meets them at inference. On tldr the ids are the same.

## Upstream
[huggingface/trl](https://github.com/huggingface/trl/tree/dd872e1bc0a1adae06d3629913d112ba23f679e2) at commit `dd872e1bc0a1adae06d3629913d112ba23f679e2` (v1.20.0, installed).

- The "upstream default" row runs `SFTTrainer`'s own dataset, collator and `DataLoader`, imported.
- Upstream's own machine settings: no workers (`dataloader_num_workers=0`), `pin_memory=True`. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| collator | [`trl/trainer/sft_trainer.py`, line 93](https://github.com/huggingface/trl/blob/dd872e1bc0a1adae06d3629913d112ba23f679e2/trl/trainer/sft_trainer.py#L93-L270) |
| tokenizing and packing | [`trl/trainer/sft_trainer.py`, line 1349](https://github.com/huggingface/trl/blob/dd872e1bc0a1adae06d3629913d112ba23f679e2/trl/trainer/sft_trainer.py#L1349-L1607) |
| best-fit packing | [`trl/data_utils.py`, line 730](https://github.com/huggingface/trl/blob/dd872e1bc0a1adae06d3629913d112ba23f679e2/trl/data_utils.py#L730-L817) |

Where our loader differs from upstream's:

- persistent workers where the sweep picks any
