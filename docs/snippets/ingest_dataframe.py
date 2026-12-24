import glob

import pandas as pd

import forebay

# A table you already have: one row per image, with its label and a score.
paths = sorted(glob.glob("data/images/*/*.jpg"))
df = pd.DataFrame(
    {
        "image": [p.removeprefix("data/images/") for p in paths],
        "label": pd.Categorical([p.split("/")[-2] for p in paths]),
        "score": [i / len(paths) for i in range(len(paths))],
    }
)

# Any table with the Arrow stream interface works the same way: a pandas or
# polars DataFrame, a pyarrow Table, a DuckDB result.
dataset = forebay.index.table(
    "data/ing_dataframe",
    df,
    file_columns={"image": forebay.index.File()},
    root_dir="data/images",
).dataset

pipe = forebay.Pipeline(
    forebay.Plan(dataset, global_batch_size=8, seed=0, where="score >= 0.5"),
    forebay.Image("image"),
    forebay.Fields("label", "score"),
).transform(forebay.Resize(64), forebay.CenterCrop(64))
step, batch = next(pipe.steps())
print(len(dataset), "rows;", batch["image"].shape, batch["label"].dtype)
print(min(batch["score"]) >= 0.5)
