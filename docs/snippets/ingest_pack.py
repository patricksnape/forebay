import forebay

n = forebay.build_pack("data/images", "data/ing_pack")      # images.pack + images.idx, in a random order
print(n, "images packed")

pipe = forebay.Pipeline(forebay.Plan(forebay.Pack("data/ing_pack"), batch=32, seed=0, shuffle=forebay.Shuffle.GLOBAL)).image(size=64)
view = pipe.plan_view(steps=4)                      # what the first 4 steps read; no IO, no GPU
(row,) = view.sql("SELECT SUM(gets) AS gets, SUM(fetched) / 1e6 AS mb FROM steps")
print(f"{round(row['gets'])} reads, {row['mb']:.2f} MB for 4 steps of 32 images")

# A pack iterates like any source. It has labels (the ImageFolder directories) but no attribute table:
# no width / height, so the crop box column holds NaN (no crop information).
for step, batch in pipe.to_numpy(0):
    print(batch["image"].shape, batch["label"][:8], batch["crop"][0])
    break
