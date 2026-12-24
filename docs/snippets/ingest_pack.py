import forebay

# Writes images.pack and images.idx, in a random order.
n = forebay.writer.build_pack("data/ing_pack", "data/images")
print(n, "images packed")

pipe = forebay.Pipeline(
    forebay.Plan(
        forebay.Pack("data/ing_pack"),
        global_batch_size=32,
        seed=0,
        shuffle=forebay.Shuffle.GLOBAL,
    ),
    forebay.Image(),
    forebay.Fields("label"),
).transform(forebay.RandomResizedCrop(64), forebay.HFlip())
# what the first 4 steps read, without IO or a GPU
view = pipe.view(steps=4)
(row,) = view.sql(
    "SELECT SUM(gets) AS gets, SUM(fetched) / 1e6 AS mb FROM steps"
)
print(
    f"{round(row['gets'])} reads, {row['mb']:.2f} MB for 4 steps of 32 images"
)

# A pack iterates like any source. Its one column is the label, the number of
# the image's class directory in sorted order. Each batch reports the crop box
# each image drew, as with any source.
for step, batch in pipe.to_numpy(0).steps():
    print(batch["image"].shape, batch["label"][:8], batch["crop"][0])
    break
