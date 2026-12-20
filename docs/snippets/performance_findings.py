# Read explain() as data: its findings come with a kind, in order of estimated
# gain.
import forebay

pipe = (
    forebay.Pipeline(
        forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0),
        forebay.Image(),
    )
    .transform(
        forebay.RandomResizedCrop(224),
        forebay.HFlip(),
        forebay.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    )
    .to_torch("cuda:0")
)
for step, batch in pipe:
    # a training step that costs nothing, so the loader is the limit
    batch["image"].mean()
    if step == 40:
        break

report = pipe.explain(print_report=False)
print(
    "loader_bound:",
    report.loader_bound,
    "| kinds:",
    [k.value for k in forebay.options.FindingKind],
)
for f in report.findings:
    print(f"[{f.kind.value:7}] gain {f.gain:.1f}  {f.title}")
    print("           do:", f.do[:90])
