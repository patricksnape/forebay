# Read explain() as data: the findings by kind, most valuable first.
import forebay as fb

pipe = (fb.Pipeline(fb.Plan(fb.Dataset("data/ds"), batch=64, seed=0))
        .image(size=224)
        .augment(fb.HFlip(0.5), fb.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        .to_torch("cuda:0"))
for step, batch in pipe:
    batch["image"].mean()                     # a training step that costs nothing: the loader is the limit
    if step == 40:
        break

report = pipe.explain(print_report=False)
print("loader_bound:", report.loader_bound, "| kinds:", [k.value for k in fb.FindingKind])
for f in report.findings:
    print(f"[{f.kind.value:7}] gain {f.gain:.1f}  {f.title}")
    print("           do:", f.do[:90])
