import forebay

dataset = forebay.Dataset("data/ds")
plan = forebay.Plan(
    dataset,
    global_batch_size=60,
    shuffle=forebay.Shuffle.NONE,
    last=forebay.Last.PARTIAL,
)
val = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(
        forebay.Resize(256), forebay.CenterCrop(224), forebay.Normalize()
    )
    .to_numpy(max_failures=0)
)

rows = []
for step, batch in val.epoch(0):
    rows += batch["row"].tolist()
print("batches:", plan.steps(0), "last:", len(batch["row"]))
every_row_once = rows == list(range(len(dataset)))
assert every_row_once
print("every row once:", every_row_once)
