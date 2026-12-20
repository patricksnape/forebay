import forebay

# indexed from sorted folders, so storage order is by class
ds = forebay.Dataset("data/ds")
for shuffle in [forebay.Shuffle.GLOBAL, forebay.Runs(8), forebay.Blocks(4, 16)]:
    plan = forebay.Plan(ds, global_batch_size=32, seed=0, shuffle=shuffle)
    view = plan.view(steps=8)
    per_step = view.sql(
        "SELECT step, COUNT(DISTINCT label) AS classes FROM samples GROUP BY step ORDER BY step"
    )
    print(
        f"{shuffle!r:18} classes per batch: {[r['classes'] for r in per_step]}"
    )
