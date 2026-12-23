# Supervised fine-tuning: TRL's packed samples

## What the canonical loader does
`reference.py` runs [TRL](https://github.com/huggingface/trl)'s `SFTTrainer` with `packing=True`,
`padding_free=True` and `completion_only_loss=True`, on trl-lib/tldr's prompt / completion records. TRL appends the
end-of-sequence token to each completion and tokenizes the prompt and the prompt + completion; the completion is
where the two diverge. It packs the records best fit decreasing over each batch of 1,000, cutting a record longer
than `max_length`. Its collator concatenates a batch's packed rows into one row, with position ids that restart in
each record and labels of -100 outside the completions.

## The Forebay pipeline
```python
--8<-- "zoo/sft_trl/forebay_loader.py"
```

- [`forebay.ingest.tokenize(prompt=...)`][forebay.ingest.tokenize] tokenizes the records once into a Megatron shard,
  with a loss mask beside it that counts each completion and its end-of-text id.
- [`DocumentPacking`][forebay.DocumentPacking] packs whole records into samples of 1,024 ids, best fit
  decreasing, over pools of 1,000 records ([`Blocks(10, 100)`][forebay.Blocks]) or the whole epoch.
- `loss_mask=True` and [`Documents(cu_seqlens=True, position_ids=True)`][forebay.Documents] give the loss's mask
  and each record's positions and segment.

## Checked against the canonical loader
`python zoo/sft_trl/check.py TLDR_DIR GPT2_DIR OUT` runs the check on the `train` split (116,722 records).

| | TRL | Forebay |
|---|---|---|
| a record's ids | tokenized as one string | the same ids for the 5,000 records compared |
| completion mask | the completion and its end id | equal |
| an epoch | every record once, cut to `max_length` | every record whole, in one sample |
| samples per epoch | 45,131 | 45,134 with pools of 1,000 records; 45,024 packing the whole epoch |

## Throughput
Batches of 8 packed samples of up to 1,024 ids, with the loss mask and position ids, to the GPU, on a Ryzen 5 3600
with an RTX 2060 SUPER. To reproduce, run `python zoo/sft_trl/bench.py TLDR_DIR GPT2_DIR OUT`. Tokenizing the
records takes 12 s with `forebay.ingest.tokenize`; TRL's own preparation takes 36 s with 6 processes.

| TRL `SFTTrainer` dataloader (8 workers) | Forebay (pools of 1,000) | Forebay (whole epoch) |
|---|---|---|
| 5,047/s | 19,454/s (x3.9) | 15,504/s (x3.1) |

## Caveats
- TRL's collator concatenates a batch's packed rows into one row, so its batches hold no padding. Forebay pads
  each sample to `max_length`: 4.6% of the ids on tldr, which the loss mask leaves out.
- TRL tokenizes the prompt and completion as one string, so tokens can merge across the boundary. Forebay
  tokenizes them apart, as a model meets them at inference. On tldr the ids are the same.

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
