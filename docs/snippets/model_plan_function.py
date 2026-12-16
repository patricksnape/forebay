import forebay

ds = forebay.Dataset("data/ds")
plan = forebay.Plan(ds, global_batch_size=64, seed=0)
pipe = (
    forebay.Pipeline(plan)
    .image()
    .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
)

# Plan step 1000 on its own: no earlier step is planned, and nothing is read.
view = pipe.plan_view(start=1000, steps=1)
print("step 1000 starts with rows", view.samples["row"][:6].tolist())
