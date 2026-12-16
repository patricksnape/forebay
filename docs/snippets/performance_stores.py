# The same plans on two storage models, local NVMe and an object store. The
# plans are planned and modelled, and nothing is read.
import forebay

# the toy images in one file, like a shard
forebay.writer.build_pack("data/images", "data/pack_perf")
src = forebay.Pack("data/pack_perf")

stores = {
    "local NVMe": dict(latency_ms=0.1, concurrency=16, bandwidth_gbps=3.0),
    "object store": dict(latency_ms=25, concurrency=64, bandwidth_gbps=1.0),
}
plans = {
    "Shuffle.GLOBAL": dict(shuffle=forebay.Shuffle.GLOBAL),
    "Runs(8)": dict(shuffle=forebay.Runs(8)),
    "Blocks(16, 4)": dict(shuffle=forebay.Blocks(16, 4)),
    "StorageWindow(reuse=1)": dict(
        window=forebay.StorageWindow(reuse=1, pool_mb=4, block_mb=1)
    ),
}

print(
    f"{'plan':16} {'GETs/sample':>11}  " + "  ".join(f"{s:>22}" for s in stores)
)
for name, kw in plans.items():
    pipe = (
        forebay.Pipeline(forebay.Plan(src, global_batch_size=32, seed=0, **kw))
        .image()
        .transform(forebay.RandomResizedCrop(128), forebay.HFlip())
    )
    view = pipe.plan_view(steps=8)
    rates = []
    for s in stores.values():
        e = view.estimate(**s)
        rates.append(f"{e['samples_per_s']:8.0f}/s, {e['binding']}-bound")
    print(
        f"{name:16} {view.summary()['gets_per_sample']:11.2f}  "
        + "  ".join(f"{r:>22}" for r in rates)
    )
