import json

import numpy as np

import forebay

# Two corpora, tokenized with make_toy_lm.py's tokenizer: chat (prompt /
# response records, whose loss mask counts the responses) and web (plain text:
# every id counts).
rng = np.random.default_rng(0)
words = [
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
with open("data/web.jsonl", "w") as f:
    for _ in range(2000):
        f.write(
            json.dumps(
                {"text": " ".join(rng.choice(words, size=rng.integers(5, 40)))}
            )
            + "\n"
        )
tok = "data/lm-tokenizer.json"
forebay.ingest.tokenize(
    "data/mix/web", "data/web.jsonl", tok, eos=1, overwrite=True
)
forebay.ingest.tokenize(
    "data/mix/chat",
    "data/lm.jsonl",
    tok,
    column="response",
    prompt="prompt",
    eos=1,
    overwrite=True,
)
indexed = forebay.index.tokens(
    "data/mix",
    "data/mix/**/*.bin",
    fields_from_path=forebay.index.Template("{corpus}/**"),
)

plan = forebay.Plan(
    indexed.dataset,
    global_batch_size=8,
    seed=0,
    weights=forebay.Mixture("corpus", proportion={"chat": 0.5}),
    units=forebay.TokenWindows(32),
)
pipe = forebay.Pipeline(plan, forebay.Tokens(loss_mask=True))
budget = pipe.token_budget(500_000)
print(budget)
