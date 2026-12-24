import forebay

cats = forebay.index.files("data/ing_u_cats", "data/images/cat/*.jpg")
dogs = forebay.index.files("data/ing_u_dogs", "data/images/dog/*.jpg")
ds = forebay.index.union(
    "data/ing_u_mix", [cats.dataset, dogs.dataset], names=["cats", "dogs"]
).dataset
a = forebay.attributes(ds)
print(a.rows, "rows;", sorted(a.keys()), a.names["dataset"])
plan = forebay.Plan(
    ds,
    global_batch_size=32,
    seed=0,
    weights=forebay.Mixture("dataset", proportion={"cats": 0.75, "dogs": 0.25}),
)
pipe = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("dataset"))
    .transform(forebay.RandomResizedCrop(32), forebay.HFlip())
    .to_numpy(0)
)
for step, batch in pipe.steps():
    print(step, "share of cats:", float((batch["dataset"] == 0).mean()))
    if step == 3:
        break
