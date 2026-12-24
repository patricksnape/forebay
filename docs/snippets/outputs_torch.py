import torch

import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=16, seed=0)
pipe = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    .transform(
        forebay.RandomResizedCrop(128), forebay.HFlip(), forebay.Normalize()
    )
    .to_torch("cuda:0")
)

# A small classifier for the 4 classes.
torch.manual_seed(0)
model = torch.nn.Sequential(
    torch.nn.Conv2d(3, 8, 3, stride=2),
    torch.nn.AdaptiveAvgPool2d(1),
    torch.nn.Flatten(),
    torch.nn.Linear(8, 4),
).cuda()
opt = torch.optim.SGD(model.parameters(), lr=0.1)

for step, batch in pipe.steps():
    # torch tensors on cuda:0, ready on the current stream
    x, y = batch["image"], batch["label"]
    loss = torch.nn.functional.cross_entropy(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step == 0:
        print(x.dtype, tuple(x.shape), x.device, "|", y.dtype, tuple(y.shape))
    if step == 3:
        print(f"step {step}: loss {loss.item():.3f}")
        break
