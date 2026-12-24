# --8<-- [start:plan]
import forebay

ds = forebay.Dataset("data/ds")
plan = forebay.Plan(ds, global_batch_size=32, seed=0)
view = plan.view(steps=16)
print("first four rows:", view.samples["row"][:4].tolist())
print("samples:", view.summary()["samples"])
# --8<-- [end:plan]

# --8<-- [start:count]
counts = view.sql(
    "SELECT label, COUNT(*) AS n FROM samples GROUP BY label ORDER BY label"
)
for record in counts:
    print(record["label"], record["n"])
# --8<-- [end:count]

# --8<-- [start:compare]
runs = plan.view(steps=16, shuffle=forebay.Runs(8))
print("global shuffle:", view.summary()["gets_per_sample"])
print("runs of eight:", runs.summary()["gets_per_sample"])
# --8<-- [end:compare]

# --8<-- [start:estimate]
estimate = view.estimate(
    latency_ms=60,
    bandwidth_gbps=1,
    concurrency=32,
    decode_ms_per_sample=0.4,
    decode_threads=10,
)
print("limiting stage:", estimate["binding"])
print("estimated samples/s:", round(estimate["samples_per_s"]))
# --8<-- [end:estimate]

# --8<-- [start:save]
view.save("data/plan", estimate=estimate)
# --8<-- [end:save]
