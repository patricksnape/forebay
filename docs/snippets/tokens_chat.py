import json
import os

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

import forebay
from forebay import writer

# A toy word-level tokenizer and chat template, so that the example needs no
# download: any chat model's tokenizer
# (transformers.AutoTokenizer.from_pretrained(...)) works, with its own
# template.
words = [
    "[UNK]",
    "[EOS]",
    "<user>",
    "<assistant>",
    "hi",
    "hello",
    "bye",
    "goodbye",
]
backend = Tokenizer(
    models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]")
)
backend.pre_tokenizer = pre_tokenizers.Whitespace()
tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=backend,
    eos_token="[EOS]",
    additional_special_tokens=["<user>", "<assistant>"],
)
template = (
    "{% for m in messages %}{% if m['role'] == 'user' %}<user> {{ m['content'] }} "
    "{% else %}<assistant> {% generation %}{{ m['content'] }} [EOS]{% endgeneration %} "
    "{% endif %}{% endfor %}"
)

os.makedirs("data", exist_ok=True)
conversation = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "hello"},
    {"role": "user", "content": "bye"},
    {"role": "assistant", "content": "goodbye"},
]
with open("data/chat.jsonl", "w") as f:
    for _ in range(500):
        f.write(json.dumps({"messages": conversation}) + "\n")

indexed = forebay.ingest.tokenize(
    "data/chat-tok",
    "data/chat.jsonl",
    tokenizer,
    column=forebay.ingest.Chat("messages", template=template),
    overwrite=True,
)
plan = forebay.Plan(
    indexed.dataset,
    global_batch_size=4,
    seed=0,
    units=forebay.TokenWindows(64, packing=forebay.DocumentPacking(pad_id=0)),
)
pipe = forebay.Pipeline(plan, forebay.Tokens(loss_mask=True)).to_numpy()
print(pipe.check())
step, batch = next(pipe.steps())
targets, mask = batch["tokens"][:, 1:], batch["loss_mask"]
print("counted ids:", [words[i] for i in targets[0][mask[0] == 1][:4]])

# Rendered ids and assistant masks from a dataset (a TRL-processed split, or any
# iterable of dicts).
rows = tokenizer.apply_chat_template(
    [conversation] * 500,
    chat_template=template,
    return_dict=True,
    return_assistant_tokens_mask=True,
)
rendered = [
    {"input_ids": ids, "assistant_masks": m}
    for ids, m in zip(rows["input_ids"], rows["assistant_masks"])
]
indexed = forebay.ingest.from_loader(
    "data/chat-rendered",
    rendered,
    {"input_ids": writer.Tokens(), "assistant_masks": writer.LossMask()},
    overwrite=True,
)
plan = forebay.Plan(
    indexed.dataset,
    global_batch_size=4,
    seed=0,
    units=forebay.TokenWindows(64, packing=forebay.DocumentPacking(pad_id=0)),
)
pipe = forebay.Pipeline(plan, forebay.Tokens(loss_mask=True)).to_numpy()
step, again = next(pipe.steps())
same_targets = bool(np.array_equal(again["loss_mask"], mask))
assert same_targets
print("same targets:", same_targets)
