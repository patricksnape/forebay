import forebay as fb

plan = fb.Plan(fb.Dataset("data/shapes/ds"), batch=8, seed=0, shuffle=fb.Shuffle.NONE)
base = fb.Pipeline(plan).image(size=128, crop=fb.Crop.NONE, flip=False).augment(fb.Normalize((0.5,) * 3, (0.25,) * 3))

for name, mx in {
    "mixup, one lambda per batch": fb.Mixup(mixup_alpha=0.8, cutmix_alpha=0.0, num_classes=4, label_smoothing=0.1),
    "cutmix, one box per pair": fb.Mixup(mixup_alpha=0.0, cutmix_alpha=1.0, num_classes=4, mode=fb.MixupMode.PAIR),
}.items():
    _, b = next(iter(base.mixup(mx).to_torch("cuda:0")))
    print(name)
    print("  label ", b["label"][:4].tolist(), "-> target", tuple(b["target"].shape), "rows sum to", b["target"].sum(1)[:2].tolist())
    print("  sample 0:", [round(v, 3) for v in b["target"][0].tolist()], " partner (7):", b["label"][7].item())
