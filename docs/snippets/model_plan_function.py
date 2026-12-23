# --8<-- [start:plan]
import forebay

dataset = forebay.Dataset("data/ds")
plan = forebay.Plan(dataset, global_batch_size=64, seed=0)

view = plan.view(start=1000, steps=1)
rows = view.samples["row"]
print(rows[:6].tolist())
# --8<-- [end:plan]

# --8<-- [start:batch]
pipe = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    .transform(
        forebay.RandomResizedCrop(224), forebay.HFlip(), forebay.Normalize()
    )
    .to_numpy()
)

batch = pipe.batch_at(1000)
assert batch["row"].tolist() == rows.tolist()
print(batch["image"].shape)
label = batch["label"][0]
print(batch["position"][0], batch["row"][0], dataset.classes[label])
# --8<-- [end:batch]
