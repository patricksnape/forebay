import forebay

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=128, seed=0)
pipe = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(
        forebay.RandomResizedCrop(224),
        forebay.HFlip(),
        forebay.Normalize(MEAN, STD),
    )
    .to_torch("cuda")
)
# Nothing is read beyond the manifest, and nothing is allocated.
rep = pipe.resources()
print(rep.text())

# Short of pinned memory: fewer staging regions and a smaller read arena,
# compared before a run.
lean = pipe.tuned(
    forebay.Tuning(
        image=forebay.tuning.Image(staging_buffers=3),
        io=forebay.tuning.IO(read_arena_mb=32),
    )
)
pinned = forebay.resources.Place.PINNED
print(
    f"pinned: {rep.total(pinned) / 1e6:.0f} MB -> {lean.resources().total(pinned) / 1e6:.0f} MB"
)
