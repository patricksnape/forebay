# A machine without a GPU: the same pipeline, delivered on the CPU.
import forebay as fb

pipe = (fb.Pipeline(fb.Plan(fb.Dataset("data/ds"), batch=32, seed=0))
        .image(size=64)
        .augment(fb.ColorJitter(0.4, 0.4, 0.4, 0.1), fb.Normalize((0.5,) * 3, (0.25,) * 3))
        .to_numpy())                         # or .to_torch("cpu"); no CUDA is touched

for step, batch in pipe:
    if step == 20:
        break
x = batch["image"]
print(type(x).__name__, x.dtype, x.shape)
report = pipe.explain(print_report=False)
for f in report.findings:
    print(f"[{f.kind.value}] {f.title}")
