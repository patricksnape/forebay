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


def run(
    on_failure: forebay.OnFailure = forebay.OnFailure.REPLACE,
    max_failures: int | None = None,
) -> None:
    """Run three steps, printing each step or the error raised."""
    pipe = (
        forebay.Pipeline(
            forebay.Plan(
                forebay.Dataset("data/ds_bad"), global_batch_size=64, seed=0
            ),
            forebay.Image(),
        )
        .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
        .to_torch("cuda:0", on_failure=on_failure, max_failures=max_failures)
    )
    try:
        for step, batch in pipe.steps():
            line = f"step {step}: failures {batch['failures']}"
            if "valid" in batch:
                line += f", valid {int(batch['valid'].sum())} of 64"
            print(line)
            if step == 2:
                break
    except forebay.errors.TooManyFailures as e:
        print("raised:", e.message)
    first = pipe.failed_samples()[0]
    print(
        f"  row {first.row}, {pathlib.Path(first.path or '').name}: {first.reason}"
    )


run()
run(max_failures=2)
run(on_failure=forebay.OnFailure.ZERO)
