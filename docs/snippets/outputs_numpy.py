import forebay as fb

plan = fb.Plan(fb.Dataset("data/ds"), batch=16, seed=0, shuffle=fb.Shuffle.NONE)
pipe = fb.Pipeline(plan).image(size=128, crop=fb.Crop.CENTER).to_numpy(0)   # no torch, no JAX

for step, batch in pipe:
    img = batch["image"]                    # numpy uint8 [16, 3, 128, 128], copied to the host
    print(type(img).__name__, img.dtype, img.shape, batch["label"][:4])
    break
