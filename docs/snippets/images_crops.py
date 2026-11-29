import forebay

plan = forebay.Plan(forebay.Dataset("data/sized"), batch=8, seed=0, shuffle=forebay.Shuffle.NONE)
wh = forebay.Pipeline(plan).attributes()
print("source of item 0:", int(wh["width"][0]), "x", int(wh["height"][0]))

modes = {
    "RANDOM_RESIZED": dict(crop=forebay.Crop.RANDOM_RESIZED, scale=(0.25, 1.0)),
    "CENTER":         dict(crop=forebay.Crop.CENTER),
    "COVER":          dict(crop=forebay.Crop.COVER),
    "NONE":           dict(crop=forebay.Crop.NONE),
    "NONE+letterbox": dict(crop=forebay.Crop.NONE, letterbox=True),
}
for name, kw in modes.items():
    pipe = forebay.Pipeline(plan).image(size=(96, 128), **kw).to_torch("cuda:0")
    for step, batch in pipe:
        x, box = batch["image"], batch["crop"][0].tolist()    # box: x, y, w, h in the source image
        print(f"{name:15} {str(tuple(x.shape)):18} {x.dtype}  source box of item 0: {[round(v) for v in box]}")
        break
