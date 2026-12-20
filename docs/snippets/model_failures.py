import pathlib
import shutil

import forebay

# Truncate every 40th JPEG in a copy of the toy images, so that those cannot be
# decoded.
shutil.copytree("data/images", "data/images_bad", dirs_exist_ok=True)
for f in sorted(pathlib.Path("data/images_bad").glob("*/*.jpg"))[::40]:
    f.write_bytes(f.read_bytes()[:100])
forebay.index.files(
    "data/ds_bad",
    "data/images_bad/**/*.jpg",
    fields_from_path=forebay.index.PARENT,
)


def run(**limits: int) -> None:
    """Run three steps with the failure limits `limits`, printing each step or
    the error raised."""
    pipe = (
        forebay.Pipeline(
            forebay.Plan(
                forebay.Dataset("data/ds_bad"), global_batch_size=64, seed=0
            ),
            forebay.Image(),
        )
        .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
        .to_torch("cuda:0", **limits)
    )
    try:
        for step, batch in pipe:
            print(
                f"step {step}: failures {batch['failures']}, skipped {batch['skipped']}, "
                f"image {tuple(batch['image'].shape)}"
            )
            if step == 2:
                break
    except RuntimeError as e:
        print("raised:", str(e).split(" (")[0])


run()
run(max_failures=2)
