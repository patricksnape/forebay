import forebay

# Writes images.pack and images.idx, in a random order.
n = forebay.build_pack("data/images", "data/ing_pack")
print(n, "images packed")

pipe = (
    forebay.Pipeline(
        forebay.Plan(
            forebay.Pack("data/ing_pack"), batch=32, seed=0, shuffle=forebay.Shuffle.GLOBAL
        )
    )
    .image()
    .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
)
view = pipe.plan_view(steps=4)  # what the first 4 steps read, without IO or a GPU
(row,) = view.sql("SELECT SUM(gets) AS gets, SUM(fetched) / 1e6 AS mb FROM steps")
print(f"{round(row['gets'])} reads, {row['mb']:.2f} MB for 4 steps of 32 images")

# A pack iterates like any source. Its labels are the ImageFolder directories, but it has no
# attribute table. Without width and height, the crop box column holds NaN.
for step, batch in pipe.to_numpy(0):
    print(batch["image"].shape, batch["label"][:8], batch["crop"][0])
    break
