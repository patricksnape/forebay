import forebay as fb

plan = fb.Plan(fb.Dataset("data/sized"), batch=8, seed=0, shuffle=fb.Shuffle.NONE)
wh = fb.Pipeline(plan).attributes()
print("source of item 0:", int(wh["width"][0]), "x", int(wh["height"][0]))

modes = {
    "RANDOM_RESIZED": dict(crop=fb.Crop.RANDOM_RESIZED, scale=(0.25, 1.0)),
    "CENTER":         dict(crop=fb.Crop.CENTER),
    "COVER":          dict(crop=fb.Crop.COVER),
    "NONE":           dict(crop=fb.Crop.NONE),
    "NONE+letterbox": dict(crop=fb.Crop.NONE, letterbox=True),
}
for name, kw in modes.items():
    pipe = fb.Pipeline(plan).image(size=(96, 128), **kw).to_torch("cuda:0")
    for step, batch in pipe:
        x, box = batch["image"], batch["crop"][0].tolist()    # box: x, y, w, h in the source image
        print(f"{name:15} {str(tuple(x.shape)):18} {x.dtype}  source box of item 0: {[round(v) for v in box]}")
        break
