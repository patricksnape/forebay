import forebay

# The toy set, read in storage order (its images are stored by class) and
# globally shuffled.
for shuffle in (forebay.Shuffle.NONE, forebay.Shuffle.GLOBAL):
    plan = forebay.Plan(
        forebay.Dataset("data/ds"),
        global_batch_size=32,
        seed=0,
        shuffle=shuffle,
    )
    pipe = forebay.Pipeline(plan, forebay.Image()).transform(
        forebay.RandomResizedCrop(64)
    )
    missing = pipe.view(steps=2).summary()["labels_missing"]
    # (4 windows over 2 epochs, one across the boundary)
    d = pipe.diversity(windows=4, steps=2)
    low, mid, worst = (
        d["diversity_min"],
        d["diversity_median"],
        d["missing_max"],
    )
    print(f"{shuffle}: first 2 steps miss {missing} labels")
    print(
        f"  diversity min {low:.2f}, median {mid:.2f}, most labels missing {worst}"
    )
