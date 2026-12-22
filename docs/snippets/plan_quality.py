import forebay

# stored by class: the files were indexed from sorted folders
ds = forebay.Dataset("data/ds")
for shuffle in (forebay.Shuffle.GLOBAL, forebay.Runs(8)):
    plan = forebay.Plan(ds, global_batch_size=32, seed=0, shuffle=shuffle)
    quality = plan.quality()
    print(quality)
    print("ok:", quality.ok, "\n")
