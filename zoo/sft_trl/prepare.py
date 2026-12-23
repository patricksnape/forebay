"""trl-lib/tldr tokenized for supervised fine-tuning, with the loss on the completions only.

    python zoo/sft_trl/prepare.py TLDR_DIR GPT2_DIR OUT

TLDR_DIR is huggingface.co/datasets/trl-lib/tldr (`data/train-00000-of-00001.parquet`: `prompt` and
`completion` columns), GPT2_DIR holds GPT-2's tokenizer files (huggingface.co/openai-community/gpt2). OUT becomes a
forebay dataset of Megatron shards: each record's prompt and completion, GPT-2's end-of-text id after it, and a
loss mask (`.loss`) that counts the completion and the end-of-text id, written by `forebay.ingest.tokenize`.
"""

import os
import sys

import forebay

tldr, gpt2, out = sys.argv[1:4]
ix = forebay.ingest.tokenize(out, os.path.join(tldr, "data", "train-00000-of-00001.parquet"), gpt2,
                            column="completion", prompt="prompt", eos=50256, overwrite=True)
print(f"{ix.rows} rows in {out}")
