"""LlamaFactory's supervised fine-tuning data for Qwen2.5-VL, run as it is: its argument parser, `get_dataset` and
`SFTDataCollatorWith4DAttentionMask`, imported from a clone (Apache-2.0) at LLAMAFACTORY_DIR.

    git clone https://github.com/hiyouga/LLaMA-Factory LLAMAFACTORY_DIR
    git -C LLAMAFACTORY_DIR checkout 6f0ec85c4aca070985c00aaf9f4984f6d84bc759

`get_dataset` renders and tokenizes every conversation before training, and opens and resizes every image to count its
tokens. The collator opens, resizes and normalises the batch's images again, pads the ids and computes the positions.

Upstream (README.md links each line, and says where this differs):
https://github.com/hiyouga/LLaMA-Factory/tree/6f0ec85c4aca070985c00aaf9f4984f6d84bc759
"""
import os
import sys


def use(clone):
    """Make the clone's `llamafactory` package importable."""
    src = os.path.join(clone, "src")
    if src not in sys.path:
        sys.path.insert(0, src)


def data(model_dir, data_dir, out):
    """(dataset, collator), as `llamafactory/train/sft/workflow.py` makes them for `prepare.py`'s conversations.

    The tokenized dataset is kept in DATA_DIR/llamafactory and read back from there (LlamaFactory's `tokenized_path`).
    The collator asks the model for its position function alone, so the model has no weights."""
    import torch
    from llamafactory.data import SFTDataCollatorWith4DAttentionMask, get_dataset, get_template_and_fix_tokenizer
    from llamafactory.hparams import get_train_args
    from llamafactory.model import load_tokenizer
    from transformers import AutoConfig, AutoModelForImageTextToText

    model_args, data_args, training_args, _, _ = get_train_args(dict(
        model_name_or_path=model_dir, stage="sft", do_train=True, finetuning_type="lora", dataset="chat",
        dataset_dir=data_dir, template="qwen2_vl", cutoff_len=4096, preprocessing_num_workers=os.cpu_count() // 2,
        tokenized_path=os.path.join(data_dir, "llamafactory"), output_dir=out, report_to="none", remove_unused_columns=False))
    tokenizer_module = load_tokenizer(model_args)
    template = get_template_and_fix_tokenizer(tokenizer_module["tokenizer"], data_args)
    dataset = get_dataset(template, model_args, data_args, training_args, stage="sft", **tokenizer_module)
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(AutoConfig.from_pretrained(model_dir))
    collate = SFTDataCollatorWith4DAttentionMask(template=template, model=model, pad_to_multiple_of=8,
                                                 label_pad_token_id=-100, **tokenizer_module)
    return dataset["train_dataset"], collate


def loader(dataset, collate, batch, workers, prefetch, shuffle=True):
    """The `DataLoader` that transformers' `Trainer` makes for them."""
    import torch

    return torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=shuffle, collate_fn=collate, drop_last=True,
                                       num_workers=workers, pin_memory=True, persistent_workers=workers > 0,
                                       prefetch_factor=prefetch if workers else None)
