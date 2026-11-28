import forebay as fb
from forebay.tools.index_files import index_files
from forebay.tools.union import union

index_files("data/ing_u_cats", "data/images/cat/*.jpg")
index_files("data/ing_u_dogs", "data/images/dog/*.jpg")
union("data/ing_u_mix", ["data/ing_u_cats", "data/ing_u_dogs"], names=["cats", "dogs"])

ds = fb.Dataset("data/ing_u_mix")
a = fb.attributes(ds)
print(a.rows, "rows;", sorted(a.keys()), a.names["dataset"])
plan = fb.Plan(ds, batch=32, seed=0, weights=fb.Mixture("dataset", proportion={"cats": 0.75, "dogs": 0.25}))
pipe = fb.Pipeline(plan).image(size=32).fields("dataset").to_numpy(0)
for step, batch in pipe:
    print(step, "share of cats:", float((batch["dataset"] == 0).mean()))
    if step == 3:
        break
