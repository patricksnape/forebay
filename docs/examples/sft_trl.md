# Pack fine-tuning records with TRL { #supervised-fine-tuning-trls-packed-samples }

Instruction data has short records. If each one filled a sample of 1,024 tokens on its
own, most of the batch would be padding. *Packing* puts several records in one sample, and
a mask limits the loss to the answers. This example packs records as TRL's `SFTTrainer`
does.

## What the original loader does { #what-the-canonical-loader-does }

`reference.py` runs `SFTTrainer` from [TRL](https://github.com/huggingface/trl) with
`packing=True`, `padding_free=True` and `completion_only_loss=True`. The data is the
prompts and completions of trl-lib/tldr.

1. **Tokenize.** TRL adds the end-of-sequence token to each completion. It tokenizes the
   prompt alone, and the prompt and completion together. The completion starts where the
   two differ.
2. **Pack.** It takes 1,000 records at a time and packs them best fit decreasing: the
   longest records first, each into the fullest sample it still fits. A record longer than
   `max_length` is cut.
3. **Collate.** It joins the samples of a batch into one long row. Position IDs start
   again in each record, and the labels are -100 outside the completions.

## The Forebay pipeline

```python
--8<-- "zoo/sft_trl/forebay_loader.py"
```

**Tokenize once.** [`forebay.ingest.tokenize(prompt=...)`][forebay.ingest.tokenize] writes
the records to a Megatron shard before training. Next to it goes a loss mask that counts
each completion and its end-of-text ID.

**Pack in the plan.** [`DocumentPacking`][forebay.DocumentPacking] puts whole records into
samples of 1,024 IDs, best fit decreasing. The shuffle decides which records can share a
sample. With [`Blocks(10, 100)`][forebay.Blocks], they come from pools of 1,000 records,
as in TRL. With `Shuffle.GLOBAL`, the whole epoch is one pool.

**Keep the records apart.** `loss_mask=True` delivers the mask for the loss.
[`Documents(cu_seqlens=True, position_ids=True)`][forebay.Documents] delivers where each
record starts and the position of each ID in its record. An attention layer can use them
to stop records from seeing each other.

## Checked against the original loader { #checked-against-the-canonical-loader }

`python zoo/sft_trl/prepare.py TLDR_DIR GPT2_DIR OUT` writes the tokenized shard. `TLDR_DIR`
holds [trl-lib/tldr](https://huggingface.co/datasets/trl-lib/tldr) and `GPT2_DIR` the
[GPT-2 tokenizer](https://huggingface.co/openai-community/gpt2). Then
`python zoo/sft_trl/check.py TLDR_DIR GPT2_DIR OUT` runs the check on the `train` split,
116,722 records.

| | TRL | Forebay |
|---|---|---|
| a record's ids | tokenized as one string | the same ids for the 5,000 records compared |
| completion mask | the completion and its end id | equal |
| an epoch | every record once, cut to `max_length` | every record whole, in one sample |
| samples per epoch | 45,131 | 45,134 with pools of 1,000 records; 45,024 packing the whole epoch |

## Throughput

The workload is batches of 8 packed samples of up to 1,024 IDs, with the loss mask and position IDs, delivered to the GPU.
See [Performance](../performance/index.md#method) for the timing and memory measurements.

To reproduce the workload, run `python zoo/sft_trl/bench.py TLDR_DIR GPT2_DIR OUT`.

<!-- zoo:rates -->

=== "A100"

    A100 40 GB with 16 CPU cores. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (0 workers) | 2,721/s | 0.09× | 0.04 GiB | 0.02 GiB | 1.08 s |
    | Optimised PyTorch (0 workers) | 30,074/s | 1.00× | 0.57 GiB | 0.09 GiB | 1.20 s |
    | Forebay default | 54,185/s | 1.80× | 0.25 GiB | 0.03 GiB | 0.16 s |
    | Forebay tuned | 54,565/s | 1.81× | 0.26 GiB | 0.03 GiB | 0.14 s |
    | Forebay default, whole-epoch packing | 41,789/s | — | 0.26 GiB | 0.03 GiB | 0.22 s |

=== "Local Ryzen"

    Ryzen 5 3600 with an RTX 2060 SUPER. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (8 workers) | 5,177/s | 0.14× | 0.60 GiB | — | 1.04 s |
    | Optimised PyTorch (0 workers) | 35,922/s | 1.00× | 1.10 GiB | — | 0.86 s |
    | Forebay default | 70,698/s | 1.97× | 0.26 GiB | — | 0.23 s |
    | Forebay tuned | 70,864/s | 1.97× | 0.25 GiB | — | 0.23 s |
    | Forebay default, whole-epoch packing | 68,923/s | — | 0.26 GiB | — | 0.29 s |

<!-- /zoo:rates -->

The rates exclude tokenisation. Whole-epoch packing changes how many records the packer considers together.

## Caveats

- **Padding.** TRL's joined row has no padding. Forebay pads each sample to `max_length`.
  On tldr that is 4.6% of the IDs, and the loss mask leaves them out.
- **The boundary between prompt and completion.** TRL tokenizes both as one string, so a
  token can span the boundary. Forebay tokenizes them apart, as a model meets them at
  inference. On tldr the IDs are the same.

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
