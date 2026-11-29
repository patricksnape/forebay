# A machine without a GPU: the same pipeline, delivered on the CPU.
import forebay

pipe = (forebay.Pipeline(forebay.Plan(forebay.Dataset("data/ds"), batch=32, seed=0))
        .image(size=64)
        .augment(forebay.ColorJitter(0.4, 0.4, 0.4, 0.1), forebay.Normalize((0.5,) * 3, (0.25,) * 3))
        .to_numpy())                         # or .to_torch("cpu"); no CUDA is touched

for step, batch in pipe:
    if step == 20:
        break
x = batch["image"]
print(type(x).__name__, x.dtype, x.shape)
report = pipe.explain(print_report=False)
for f in report.findings:
    print(f"[{f.kind.value}] {f.title}")
