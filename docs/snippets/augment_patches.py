import forebay

plan = forebay.Plan(
    forebay.Dataset("data/volumes"), global_batch_size=4, seed=0
)
pipe = (
    forebay.Pipeline(plan)
    .patches(
        size=(32, 32, 32),
        samples=4,
        pos=1.0,
        neg=1.0,
        intensity=(-600.0, 200.0, 0.0, 1.0),
    )
    .to_torch("cuda:0")
)

view = pipe.plan_view(steps=2)  # the centres are planned, so no volume is read
print(
    "planned:",
    {
        k: view.samples[k][:4].tolist()
        for k in ("row", "class", "centre_d", "start_d")
    },
)

for step, batch in pipe:
    print(
        "image",
        batch["image"].dtype,
        tuple(batch["image"].shape),
        " label",
        batch["label"].dtype,
        tuple(batch["label"].shape),
    )
    print(
        "class",
        batch["class"].tolist(),
        " foreground share",
        " ".join(
            f"{v:.2f}"
            for v in batch["label"].flatten(1).float().mean(1).tolist()
        ),
    )
    break
