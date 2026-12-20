# On a machine without a GPU, the same pipeline delivers its batches on the CPU.
import forebay

pipe = (
    forebay.Pipeline(
        forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=32, seed=0),
        forebay.Image(),
    )
    .transform(
        forebay.RandomResizedCrop(64),
        forebay.HFlip(),
        forebay.ColorJitter(0.4, 0.4, 0.4, 0.1),
        forebay.Normalize((0.5,) * 3, (0.25,) * 3),
    )
    .to_numpy()  # or .to_torch("cpu"); neither touches CUDA
)

for step, batch in pipe:
    if step == 20:
        break
x = batch["image"]
print(type(x).__name__, x.dtype, x.shape)
report = pipe.explain(print_report=False)
for f in report.findings:
    print(f"[{f.kind.value}] {f.title}")
