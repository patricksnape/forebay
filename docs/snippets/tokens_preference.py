# Preference pairs for DPO: each pair tokenized once into one row, both sides
# delivered in the same slot.
import json

import torch
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast
from trl.trainer.dpo_trainer import DataCollatorForPreference

import forebay
from tokens_preference_map import dpo_inputs

# data/lm-tokenizer.json: the toy word-level tokenizer from make_toy_lm.py.
tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=Tokenizer.from_file("data/lm-tokenizer.json"),
    eos_token="[EOS]",
    pad_token="[PAD]",
)
pairs = [
    ("what is two plus three", " five", " six"),
    ("what is five minus one", " four", " six"),
    ("two plus four", " six", " five"),
]
with open("data/prefs.jsonl", "w") as f:
    for prompt, chosen, rejected in pairs * 4:
        f.write(
            json.dumps(
                {"prompt": prompt, "chosen": chosen, "rejected": rejected}
            )
            + "\n"
        )
forebay.ingest.tokenize(
    "data/prefs-tok",
    "data/prefs.jsonl",
    tokenizer,
    column=forebay.ingest.Preference(),
    overwrite=True,
)

plan = forebay.Plan(
    forebay.Dataset("data/prefs-tok"), global_batch_size=4, seed=0
)
pipe = forebay.Pipeline(
    plan, forebay.Fields(*forebay.ingest.Preference.COLUMNS)
).to_torch("cpu")
for step, batch in pipe.epoch(0):
    inputs = dpo_inputs(batch, pad_id=tokenizer.pad_token_id)

# The same tensors as TRL's collator makes from each pair's prompt and
# completions.
examples = []
for i in range(len(batch["row"])):
    pair = {}
    for side in ("chosen", "rejected"):
        a, b = batch[forebay.keys.offsets_of(f"{side}_ids")][i : i + 2].tolist()
        ids, mask = (
            batch[f"{side}_ids"][a:b].tolist(),
            batch[f"{side}_loss_mask"][a:b].tolist(),
        )
        n = mask.index(1)
        pair["prompt_ids"], pair[f"{side}_ids"] = ids[:n], ids[n:]
    examples.append(pair)
reference = DataCollatorForPreference(pad_token_id=tokenizer.pad_token_id)(
    examples
)
assert all(
    torch.equal(inputs[k], reference[k])
    for k in ("input_ids", "attention_mask", "completion_mask")
)
print(
    inputs["input_ids"].shape,
    int(inputs["completion_mask"].sum()),
    "completion tokens",
)
