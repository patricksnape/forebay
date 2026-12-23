"""Megatron-Core's GPT pretraining data (megatron/core/datasets/gpt_dataset.py), as Megatron-LM's
pretrain_gpt.py builds it: `GPTDataset` through `BlendedMegatronDatasetBuilder`, over one `.bin` / `.idx` prefix.

Each epoch shuffles the documents, concatenates them, cuts the stream into samples of `sequence_length + 1` ids
(consecutive samples share one id) and shuffles the samples (`_build_document_sample_shuffle_indices`). A sample
is `tokens` and `labels` (its ids shifted by one), `loss_mask` and `position_ids`
(`_get_ltor_masks_and_position_ids`: with `reset_position_ids`, positions restart after each end-of-document id;
with `eod_mask_loss`, the loss is 0 where the input is that id).

Upstream (README.md links each line, and says where this differs):
https://github.com/NVIDIA/Megatron-LM/tree/f7aa73b2d9cdda75421be7067d221a5cb90e0f43
"""

import os

from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig, _get_ltor_masks_and_position_ids

__all__ = ["dataset", "_get_ltor_masks_and_position_ids"]

EOD = 50256  # GPT-2's end-of-text id


class Tokenizer:
    """What GPTDataset reads of Megatron's tokenizer: its end-of-document and padding ids."""

    eod, pad, bos = EOD, EOD, None
    unique_identifiers = {"class": "gpt2"}
    vocab_size = 50257


def dataset(prefix: str, seq: int, samples: int, cache: str, seed: int = 1234) -> GPTDataset:
    """The training split of `prefix` (`.bin` / `.idx`), `samples` samples of `seq` ids, as Megatron-LM's flags
    `--reset-position-ids --reset-attention-mask --eod-mask-loss --no-create-attention-mask-in-dataloader`
    configure it (flash attention takes no dense mask)."""
    config = GPTDatasetConfig(random_seed=seed, sequence_length=seq, blend=([prefix], None), split="100,0,0",
                              tokenizer=Tokenizer(), reset_position_ids=True, reset_attention_mask=True,
                              eod_mask_loss=True, create_attention_mask=False, path_to_cache=cache,
                              mmap_bin_files=True)
    os.makedirs(cache, exist_ok=True)
    return BlendedMegatronDatasetBuilder(GPTDataset, [samples, None, None], lambda: True, config).build()[0]
