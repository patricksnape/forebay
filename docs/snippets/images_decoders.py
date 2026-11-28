import forebay as fb

plan = fb.Plan(fb.Dataset("data/sized"), batch=32, seed=0, shuffle=fb.Shuffle.NONE)


def first(**kw):
    pipe = fb.Pipeline(plan).image(size=64, crop=fb.Crop.CENTER, **kw).to_torch("cuda:0")
    for step, batch in pipe:
        return batch["image"].float()


ref = first()                                                   # defaults: CPU decode, GPU resize
variants = {
    "jpeg=GPU (nvJPEG)":          dict(jpeg=fb.Jpeg.GPU),
    "jpeg=HARDWARE, share 0.5":   dict(jpeg=fb.Jpeg.HARDWARE, jpeg_share=0.5),
    "resize=CPU":                 dict(resize=fb.Resize.CPU),
    "dct_scaling=False":          dict(dct_scaling=False),
    "BICUBIC":                    dict(interpolation=fb.Interpolation.BICUBIC),
}
print(f"{'variant':26} {'max |diff|':>10} {'mean |diff|':>12}   (levels of 255, against the defaults)")
for name, kw in variants.items():
    d = (first(**kw) - ref).abs()
    print(f"{name:26} {d.max().item():10.0f} {d.mean().item():12.3f}")
