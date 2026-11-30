from typing import Any

import forebay

plan = forebay.Plan(forebay.Dataset("data/sized"), batch=32, seed=0, shuffle=forebay.Shuffle.NONE)


def first(**kw: Any) -> Any:
    """Return the first batch of images, as float, decoded with the options `kw`."""
    pipe = forebay.Pipeline(plan).image(size=64, crop=forebay.Crop.CENTER, **kw).to_torch("cuda:0")
    for step, batch in pipe:
        return batch["image"].float()


ref = first()  # defaults: CPU decode, GPU resize
variants = {
    "jpeg=GPU (nvJPEG)": dict(jpeg=forebay.Jpeg.GPU),
    "jpeg=HARDWARE, share 0.5": dict(jpeg=forebay.Jpeg.HARDWARE, jpeg_share=0.5),
    "resize=CPU": dict(resize=forebay.Resize.CPU),
    "dct_scaling=False": dict(dct_scaling=False),
    "BICUBIC": dict(interpolation=forebay.Interpolation.BICUBIC),
    "AREA": dict(interpolation=forebay.Interpolation.AREA),
}
print(
    f"{'variant':26} {'max |diff|':>10} {'mean |diff|':>12}   (levels of 255, against the defaults)"
)
for name, kw in variants.items():
    d = (first(**kw) - ref).abs()
    print(f"{name:26} {d.max().item():10.0f} {d.mean().item():12.3f}")
