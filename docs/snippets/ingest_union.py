import forebay
from forebay.tools.union import union

forebay.index.files("data/ing_u_cats", "data/images/cat/*.jpg")
forebay.index.files("data/ing_u_dogs", "data/images/dog/*.jpg")
union(
    "data/ing_u_mix",
    [forebay.Dataset("data/ing_u_cats"), forebay.Dataset("data/ing_u_dogs")],
    names=["cats", "dogs"],
)

ds = forebay.Dataset("data/ing_u_mix")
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
for step, batch in pipe:
    print(step, "share of cats:", float((batch["dataset"] == 0).mean()))
    if step == 3:
        break
