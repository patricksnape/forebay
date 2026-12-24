"""ResNet-50 training (AMP, batch 128) fed by forebay: the IO-free ceiling (Pipeline.ceiling), the
Plan.view estimate, the measured training rate, and explain(). python bench/plan/e2e_ceiling.py URI SHUFFLE"""
import sys
import time

import torch
import torchvision
import forebay as fb

uri, shuffle = sys.argv[1], {"global": fb.Shuffle.GLOBAL, "none": fb.Shuffle.NONE}[sys.argv[2]]
arch = sys.argv[3] if len(sys.argv) > 3 else "resnet50"
size = int(sys.argv[4]) if len(sys.argv) > 4 else 224
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 80
kw = dict(endpoint="http://localhost:9000") if uri.startswith("s3") else {}
torch.backends.cudnn.benchmark = True
model = getattr(torchvision.models, arch)().cuda().to(memory_format=torch.channels_last)
opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
scaler = torch.amp.GradScaler()
mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1) * 255
std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1) * 255


def norm(b):
    b["image"] = ((b["image"].float() - mean) / std).contiguous(memory_format=torch.channels_last)
    return b


def step(b):
    with torch.autocast("cuda", dtype=torch.float16):
        loss = torch.nn.functional.cross_entropy(model(b["image"]), b["label"] % 1000)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()


pipe = (fb.Pipeline(fb.Plan(fb.Dataset(uri, **kw), global_batch_size=128, shuffle=shuffle), fb.Image(), fb.Fields("label")).transform(fb.RandomResizedCrop(size), fb.HFlip()).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=10))).map(norm))
c = pipe.ceiling(step, steps=30, warmup=10)
view = pipe.plan.view(steps=steps)
est = view.estimate()
it = pipe.steps()
for _ in range(10):
    step(next(it)[1])
torch.cuda.synchronize()
t = time.perf_counter()
for _ in range(steps):
    step(next(it)[1])
torch.cuda.synchronize()
rate = steps * 128 / (time.perf_counter() - t)
print(f"{arch}@{size} {uri.split('://')[0] if '://' in uri else 'local'} {shuffle}: ceiling {c['samples_per_s']:.0f} img/s "
      f"({c['step_ms']:.0f} ms/step); estimate {est['samples_per_s']:.0f} ({est['binding']}-bound; io "
      f"{est['stage_samples_per_s']['io']:.0f}/s); measured training {rate:.0f} img/s")
print(pipe.explain())
