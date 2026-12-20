import os

import numpy as np

import forebay

# A toy tokenized corpus: `web` and `code` shards of uint16 ids, as a tokenizer
# writes them.
rng = np.random.default_rng(0)
for corpus, files in (("web", 6), ("code", 3)):
    os.makedirs(f"data/corpus/{corpus}", exist_ok=True)
    for k in range(files):
        ids = rng.integers(0, 50_000, size=200_000, dtype=np.uint16)
        path = f"data/corpus/{corpus}/{k:03d}.npy"
        np.save(path, ids)

indexed = forebay.index.tokens(
    "data/corpus",
    "data/corpus/**/*.npy",
    fields_from_path=forebay.index.Template("{corpus}/**"),
)
plan = forebay.Plan(
    indexed.dataset,
    global_batch_size=32,
    seed=0,
    weights=forebay.Mixture("corpus", proportion={"code": 0.3}),
    # 128 windows per read, shuffled among 8192
    shuffle=forebay.Blocks(128, 64),
    units=forebay.TokenWindows(1024),
)
pipe = forebay.Pipeline(plan, forebay.Tokens()).to_torch("cuda")

names = forebay.attributes(indexed.dataset).names["corpus"]
code = 0
for step, batch in pipe.steps():
    tokens = batch["tokens"]  # int64 (32, 1025) on the GPU
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    code += int((batch["source"] == names.index("code")).sum())
    if step == 99:
        break
print(
    tuple(inputs.shape), tuple(targets.shape), inputs.dtype, inputs.device.type
)
print(f"code share: {code / (100 * 32):.3f}")
print("steps per epoch:", plan.steps(0))
