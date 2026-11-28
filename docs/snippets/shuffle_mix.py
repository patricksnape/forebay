import forebay as fb

ds = fb.Dataset("data/ds")                  # indexed from sorted folders: storage order is by class
for shuffle in [fb.Shuffle.GLOBAL, fb.Runs(8), fb.Blocks(4, 16)]:
    view = fb.Pipeline(fb.Plan(ds, batch=32, seed=0, shuffle=shuffle)).image(size=128).plan_view(steps=8)
    per_step = view.sql("SELECT step, COUNT(DISTINCT label) AS classes FROM samples GROUP BY step")
    print(f"{shuffle!r:18} classes per batch: {[r['classes'] for r in per_step]}")
