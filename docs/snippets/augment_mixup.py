import forebay

plan = forebay.Plan(
    forebay.Dataset("data/shapes/ds"),
    global_batch_size=8,
    seed=0,
    shuffle=forebay.Shuffle.NONE,
)
base = forebay.Pipeline(
    plan, forebay.Image(), forebay.Fields("label")
).transform(
    forebay.Resize((128, 128)), forebay.Normalize((0.5,) * 3, (0.25,) * 3)
)

for name, mx in {
    "mixup, one lambda per batch": forebay.Mixup(
        mixup_alpha=0.8, cutmix_alpha=0.0, num_classes=4, label_smoothing=0.1
    ),
    "cutmix, one box per pair": forebay.Mixup(
        mixup_alpha=0.0,
        cutmix_alpha=1.0,
        num_classes=4,
        mode=forebay.MixupMode.PAIR,
    ),
}.items():
    _, b = next(base.mixup(mx).to_torch("cuda:0").steps())
    print(name)
    print(
        "  label ",
        b["label"][:4].tolist(),
        "-> target",
        tuple(b["target"].shape),
        "rows sum to",
        b["target"].sum(1)[:2].tolist(),
    )
    print(
        "  sample 0:",
        [round(v, 3) for v in b["target"][0].tolist()],
        " partner (7):",
        b["label"][7].item(),
    )
