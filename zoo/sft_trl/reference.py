"""TRL's supervised fine-tuning data (github.com/huggingface/trl, trl 1.20, `trl/trainer/sft_trainer.py`): the
prompt-completion records of trl-lib/tldr through `SFTTrainer` with `packing=True` (`packing_strategy="bfd"`),
`padding_free=True` and `completion_only_loss=True`, as its SFT recipe trains.

`SFTTrainer._prepare_dataset` appends the end-of-sequence token to each completion (`add_eos`), tokenizes the
prompt and the prompt + completion and marks the completion where the two diverge (`tokenize_fn`,
`common_prefix_length`), then packs the records (`trl.data_utils.pack_dataset`: best fit decreasing over each
`map` batch of 1,000 records, a record longer than `max_length` cut to it). Its collator concatenates a batch's
packed rows into one row with `position_ids` that restart in each record, and labels of -100 outside the
completions.

Upstream (README.md links each line, and says where this differs):
https://github.com/huggingface/trl/tree/dd872e1bc0a1adae06d3629913d112ba23f679e2
"""

import os

from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config
from trl import SFTConfig, SFTTrainer
from trl.trainer.sft_trainer import common_prefix_length


def tokenizer(gpt2: str):  # noqa: ANN201
    tok = AutoTokenizer.from_pretrained(gpt2)
    tok.pad_token = tok.eos_token
    return tok


def tokenize(tok, prompt: str, completion: str) -> tuple[list[int], list[int]]:  # noqa: ANN001
    """One record's `input_ids` and `completion_mask`, as `add_eos` and `tokenize_fn` make them
    (non-conversational prompt-completion)."""
    if not completion.endswith(tok.eos_token):
        completion = completion + tok.eos_token
    prompt_ids = tok(prompt)["input_ids"]
    ids = tok(prompt + completion)["input_ids"]
    n = common_prefix_length(prompt_ids, ids)
    return ids, [0] * n + [1] * (len(ids) - n)


def trainer(parquet: str, gpt2: str, out: str, max_length: int = 1024, batch: int = 8, workers: int = 0,
            prefetch: int | None = None) -> SFTTrainer:
    """An SFTTrainer over the records (a one-layer GPT-2 stands in for the model: the data does not depend on
    it). `trainer.train_dataset` is the packed dataset, `trainer.get_train_dataloader()` its training batches."""
    from datasets import load_dataset

    ds = load_dataset("parquet", data_files=parquet, split="train")
    model = AutoModelForCausalLM.from_config(GPT2Config(n_layer=1, n_head=2, n_embd=64, n_positions=max_length))
    args = SFTConfig(output_dir=out, max_length=max_length, packing=True, packing_strategy="bfd",
                     padding_free=True, completion_only_loss=True, per_device_train_batch_size=batch,
                     dataloader_num_workers=workers, dataloader_pin_memory=True, report_to=[],
                     dataloader_prefetch_factor=prefetch if workers else None,
                     dataloader_persistent_workers=workers > 0,
                     dataset_num_proc=os.cpu_count() // 2)
    return SFTTrainer(model=model, args=args, train_dataset=ds, processing_class=tokenizer(gpt2))
