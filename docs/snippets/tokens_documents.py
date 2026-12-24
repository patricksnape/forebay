import os

import numpy as np

import forebay

EOS = 0
rng = np.random.default_rng(0)
os.makedirs("data/docs", exist_ok=True)
# Documents of 50 to 400 ids, each ending in EOS, in one stream.
docs = [
    np.append(rng.integers(100, 50_000, size=rng.integers(50, 400)), EOS)
    for _ in range(2000)
]
np.save("data/docs/000.npy", np.concatenate(docs).astype(np.uint16))

indexed = forebay.index.tokens("data/docs", "data/docs/*.npy")
plan = forebay.Plan(
    indexed.dataset,
    global_batch_size=8,
    seed=0,
    units=forebay.TokenWindows(512),
)
pipe = forebay.Pipeline(
    plan,
    forebay.Tokens(
        documents=forebay.Documents(
            cu_seqlens=True, position_ids=True, eos=EOS
        ),
        fim=forebay.FIM(
            rate=0.5, prefix_id=1, middle_id=2, suffix_id=3, eos=EOS
        ),
    ),
).to_torch("cuda")
step, batch = next(pipe.steps())
inputs = batch["tokens"][:, :-1]
print(tuple(inputs.shape), tuple(batch["position_ids"].shape))
print(
    "segments:", len(batch["cu_seqlens"]) - 1, "longest:", batch["max_seqlen"]
)
print(
    "cu_seqlens starts at",
    int(batch["cu_seqlens"][0]),
    "and ends at",
    int(batch["cu_seqlens"][-1]),
)
