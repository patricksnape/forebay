import json
import os

import torch
from tokenizers import Tokenizer, models, pre_tokenizers

import forebay

# A toy word-level tokenizer, so that the example needs no download: any
# tokenizer.json works.
words = [
    "[UNK]",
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
]
tokenizer = Tokenizer(
    models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]")
)
tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

os.makedirs("data", exist_ok=True)
with open("data/sft.jsonl", "w") as f:
    for q, a in [
        ("what is two plus three", "five"),
        ("what is five minus one", "four"),
    ] * 500:
        f.write(json.dumps({"prompt": q, "response": a}) + "\n")

indexed = forebay.ingest.tokenize(
    "data/sft-tok",
    "data/sft.jsonl",
    tokenizer,
    column="response",
    prompt="prompt",
    eos=1,
    overwrite=True,
)
plan = forebay.Plan(
    indexed.dataset,
    global_batch_size=4,
    seed=0,
    units=forebay.TokenWindows(64, packing=forebay.DocumentPacking(pad_id=0)),
)
pipe = forebay.Pipeline(
    plan,
    forebay.Tokens(
        loss_mask=True, documents=forebay.Documents(cu_seqlens=True)
    ),
).to_torch("cuda")
step, batch = next(pipe.steps())
inputs, targets, mask = (
    batch["tokens"][:, :-1],
    batch["tokens"][:, 1:],
    batch["loss_mask"],
)
print(tuple(inputs.shape), tuple(mask.shape), mask.dtype)
print(
    f"targets that count: {mask.mean().item():.2f}, padding: {(inputs == 0).float().mean().item():.2f}"
)
counted = torch.unique(targets[mask.bool()]).tolist()
print("counted ids:", [words[i] for i in counted])
