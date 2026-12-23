# A toy supervised fine-tuning set, tokenized into data/lm-tok: prompt /
# response records and a word-level tokenizer (data/lm-tokenizer.json), so that
# the language-model examples need no download.
import json
import os

from tokenizers import Tokenizer, models, pre_tokenizers

import forebay

words = [
    "[PAD]",
    "[EOS]",
    "what",
    "is",
    "two",
    "plus",
    "three",
    "four",
    "five",
    "minus",
    "one",
    "six",
]
tokenizer = Tokenizer(
    models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[PAD]")
)
tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
os.makedirs("data", exist_ok=True)
tokenizer.save("data/lm-tokenizer.json")
pairs = [
    ("what is two plus three", "five"),
    ("what is five minus one", "four"),
    ("two plus four", "six"),
]
with open("data/lm.jsonl", "w") as f:
    for q, a in pairs * 200:
        f.write(json.dumps({"prompt": q, "response": a}) + "\n")
# The prompt's ids count 0 in the loss mask; the response's and the
# end-of-document id (1) count 1.
forebay.ingest.tokenize(
    "data/lm-tok",
    "data/lm.jsonl",
    tokenizer,
    column="response",
    prompt="prompt",
    eos=1,
    overwrite=True,
)
