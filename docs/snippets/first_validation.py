import forebay

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# A validation pass: every row once, in storage order, the last short batch
# kept, and a failed read an error rather than a sample silently filled from
# another (with 256 images, batches of 60 leave a last batch of 16).
dataset = forebay.Dataset("data/ds")
plan = forebay.Plan(
    dataset,
    global_batch_size=60,
    shuffle=forebay.Shuffle.NONE,
    last=forebay.Last.PARTIAL,
)
val = (
    forebay.Pipeline(plan)
    .image()
    .transform(
        forebay.Resize(73), forebay.CenterCrop(64), forebay.Normalize(MEAN, STD)
    )
    .to_numpy(max_failures=0)
)

rows = []
for step, batch in val.epoch(0):  # one epoch: the loop ends
    rows += batch["row"].tolist()
print("batches:", val.steps_per_epoch(0), "last:", len(batch["row"]))
every_row_once = sorted(rows) == list(range(len(dataset)))
assert every_row_once
print("every row once:", every_row_once)
