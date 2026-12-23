"""TinyStories tokenized with GPT-2, as nanoGPT prepares a corpus, for the language-model entries.

    python zoo/lm_nanogpt/prepare.py TINYSTORIES_DIR OUT

TINYSTORIES_DIR holds `TinyStoriesV2-GPT4-train.txt` and `-valid.txt` (huggingface.co/datasets/roneneldan/
TinyStories) and `gpt2/tokenizer.json` (huggingface.co/openai-community/gpt2). The stories (separated by
`<|endoftext|>` lines) become OUT/train and OUT/val: each one Megatron shard, `00000.bin` / `.idx`, written by
`forebay.ingest.tokenize` with GPT-2's tokenizer and its end-of-text id (50256) after every story, as nanoGPT's
`data/openwebtext/prepare.py` writes `train.bin` (`enc.encode_ordinary(text)` then `enc.eot_token`). The
`.bin` is byte for byte nanoGPT's `train.bin` (uint16 ids, one stream; OUT/train.bin and OUT/val.bin link to
them, nanoGPT's layout), the shard is what Megatron-LM reads, and forebay reads either in place.
"""

import glob
import json
import os
import sys

import forebay

src, out = sys.argv[1:3]
for split, name in (("train", "TinyStoriesV2-GPT4-train.txt"), ("val", "TinyStoriesV2-GPT4-valid.txt")):
    jsonl = os.path.join(out, f"{split}.jsonl")
    os.makedirs(out, exist_ok=True)
    n = 0
    with open(os.path.join(src, name), encoding="utf-8") as f, open(jsonl, "w", encoding="utf-8") as w:
        story: list[str] = []
        for line in f:
            if line.strip() == "<|endoftext|>":
                if story:
                    w.write(json.dumps({"text": "".join(story).strip()}) + "\n")
                    n += 1
                story = []
            else:
                story.append(line)
        if story:
            w.write(json.dumps({"text": "".join(story).strip()}) + "\n")
            n += 1
    ix = forebay.ingest.tokenize(os.path.join(out, split), jsonl, os.path.join(src, "gpt2"), eos=50256,
                                shard_mb=4000, overwrite=True)
    (shard,) = glob.glob(os.path.join(out, split, "data", "tokens-*", "00000.bin"))
    # nanoGPT's layout: OUT/train.bin and OUT/val.bin
    link = os.path.join(out, f"{split}.bin")
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(os.path.relpath(shard, out), link)
    ids = os.path.getsize(shard) // 2
    print(f"{split}: {n} stories, {ids} ids, {ix.rows} rows")
