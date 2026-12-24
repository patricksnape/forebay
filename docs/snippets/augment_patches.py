import forebay

# Four 32^3 boxes per volume, half centred on foreground labels.
plan = forebay.Plan(
    forebay.Dataset("data/volumes"),
    global_batch_size=4,
    seed=0,
    units=forebay.Boxes(
        size=(32, 32, 32),
        per_row=4,
        center=forebay.Foreground("label", fraction=0.5),
    ),
)
pipe = forebay.Pipeline(
    plan,
    forebay.Tensor(
        "image", role=forebay.Role.IMAGE, intensity=(-600.0, 200.0, 0.0, 1.0)
    ),
    forebay.Tensor("label", role=forebay.Role.MASK, belongs_to="image"),
).to_torch("cuda:0")

view = plan.view(steps=2)  # the centres are planned, so no volume is read
print(
    "planned:",
    {
        k: view.samples[k][:4].tolist()
        for k in ("row", "class", "center_d", "start_d")
    },
)

for step, batch in pipe.steps():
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
