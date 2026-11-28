import forebay as fb

fb.build_pack("data/images", "data/pack")   # one file of images, in a random order
src = fb.Pack("data/pack")

orders = {
    "fb.Shuffle.GLOBAL": dict(shuffle=fb.Shuffle.GLOBAL),
    "fb.Runs(8)": dict(shuffle=fb.Runs(8)),
    "fb.Blocks(16, 4)": dict(shuffle=fb.Blocks(16, 4)),
    "fb.Shuffle.NONE": dict(shuffle=fb.Shuffle.NONE),
    "fb.Window(reuse=2)": dict(window=fb.Window(reuse=2, pool_mb=4, block_mb=1)),
}
print(f"{'plan':20} {'reads':>6} {'MB read':>8}")
for name, kw in orders.items():
    pipe = fb.Pipeline(fb.Plan(src, batch=32, seed=0, **kw)).image(size=128)
    view = pipe.plan_view(steps=8)          # what the first 8 steps read; no IO, no GPU
    (row,) = view.sql("SELECT SUM(gets) AS gets, SUM(fetched) / 1e6 AS mb FROM steps")
    print(f"{name:20} {round(row['gets']):6d} {row['mb']:8.2f}")
