import pathlib
import shutil

import forebay as fb
from forebay.tools.index_files import index_files

# Truncate every 40th JPEG of a copy of the toy images, so that they cannot be decoded.
shutil.copytree("data/images", "data/images_bad", dirs_exist_ok=True)
for f in sorted(pathlib.Path("data/images_bad").glob("*/*.jpg"))[::40]:
    f.write_bytes(f.read_bytes()[:100])
index_files("data/ds_bad", "data/images_bad/**/*.jpg", label="parent")


def run(**limits):
    pipe = fb.Pipeline(fb.Plan(fb.Dataset("data/ds_bad"), batch=64, seed=0)).image(size=64).to_torch("cuda:0", **limits)
    try:
        for step, batch in pipe:
            print(f"step {step}: failures {batch['failures']}, skipped {batch['skipped']}, "
                  f"image {tuple(batch['image'].shape)}")
            if step == 2:
                break
    except RuntimeError as e:
        print("raised:", str(e).split(" (")[0])


run()
run(max_failures=2)
