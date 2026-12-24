import forebay

plan = forebay.Plan(
    forebay.Dataset("data/sized"),
    global_batch_size=8,
    seed=0,
    shuffle=forebay.Shuffle.NONE,
)
wh = forebay.attributes(plan.dataset)
print("source of item 0:", int(wh["width"][0]), "x", int(wh["height"][0]))

chains = {
    "RandomResizedCrop": [
        forebay.RandomResizedCrop((96, 128), scale=(0.25, 1.0)),
        forebay.HFlip(),
    ],
    "Resize, CenterCrop": [forebay.Resize(146), forebay.CenterCrop((96, 128))],
    "Resize COVER": [
        forebay.Resize((96, 128), fit=forebay.Fit.COVER),
        forebay.HFlip(),
    ],
    "Resize": [forebay.Resize((96, 128))],
    "Resize CONTAIN": [forebay.Resize((96, 128), fit=forebay.Fit.CONTAIN)],
}
for name, ops in chains.items():
    pipe = (
        forebay.Pipeline(plan, forebay.Image())
        .transform(*ops)
        .to_torch("cuda:0")
    )
    for step, batch in pipe.steps():
        # box: x, y, w, h in the source image
        x, box = batch["image"], batch["crop"][0].tolist()
        print(
            f"{name:18} {str(tuple(x.shape)):18} {x.dtype}  source box of item 0: {[round(v) for v in box]}"
        )
        break
