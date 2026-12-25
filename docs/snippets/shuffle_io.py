import forebay

# the images in one file, in a random order
forebay.writer.build_pack("data/pack", "data/images")
src = forebay.Pack("data/pack")

orders = {
    "forebay.Shuffle.GLOBAL": dict(shuffle=forebay.Shuffle.GLOBAL),
    "forebay.Runs(8)": dict(shuffle=forebay.Runs(8)),
    "forebay.Blocks(16, 4)": dict(shuffle=forebay.Blocks(16, 4)),
    "forebay.Shuffle.NONE": dict(shuffle=forebay.Shuffle.NONE),
    "forebay.StorageWindow(reuse=2)": dict(
        shuffle=forebay.StorageWindow(reuse=2, pool_mb=4, block_mb=1)
    ),
}
print(f"{'plan':20} {'reads':>6} {'MB read':>8}")
for name, kw in orders.items():
    plan = forebay.Plan(src, global_batch_size=32, seed=0, **kw)
    # what the first 8 steps read, with no IO and no GPU
    view = plan.view(steps=8)
    (row,) = view.sql(
        "SELECT SUM(gets) AS gets, SUM(fetched) / 1e6 AS mb FROM steps"
    )
    print(f"{name:20} {round(row['gets']):6d} {row['mb']:8.2f}")
