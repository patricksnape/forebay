import numpy as np
import torch

import forebay

# Each epoch gets a new plan, weighted by the losses of the epoch before: rows
# the model gets wrong are drawn more often. data/imb has 400 images: cat 240,
# dog 100, fox 50, owl 10.
ds = forebay.Dataset("data/imb")
attrs = forebay.attributes(ds)
# The class of each row as a category code, and the name of each code.
kind, names = np.asarray(attrs["kind"]), attrs.names["kind"]
n = len(kind)

torch.manual_seed(0)
model = torch.nn.Linear(3 * 24 * 24, 4).cuda()
opt = torch.optim.SGD(model.parameters(), lr=0.01)
weights = np.ones(n)

for epoch in range(4):
    plan = forebay.Plan(
        ds,
        global_batch_size=50,
        seed=epoch,
        weights=weights.tolist(),
        last=forebay.Last.PARTIAL,
    )
    pipe = (
        forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
        .transform(forebay.RandomResizedCrop(24), forebay.HFlip())
        .to_torch("cuda:0")
    )
    loss_sum = torch.zeros(n, device="cuda")
    seen = torch.zeros(n, device="cuda")
    # One epoch of this plan. Iterating the pipeline itself (not pipe.epoch(0))
    # continues from a state loaded with load_state_dict, so a resumed run picks
    # up mid-epoch.
    end = plan.epoch_bounds(0)[1]
    for step, batch in pipe.steps():
        x = batch["image"].float().flatten(1) / 255
        losses = torch.nn.functional.cross_entropy(
            model(x), batch["label"].long(), reduction="none"
        )
        losses.mean().backward()
        opt.step()
        opt.zero_grad()
        rows = torch.as_tensor(batch["row"], device="cuda").long()
        loss_sum.index_add_(0, rows, losses.detach())
        seen.index_add_(0, rows, torch.ones_like(losses))
        if step + 1 == end:
            break
    # With several GPUs, all-reduce loss_sum and seen here
    # (torch.distributed.all_reduce): every rank then builds the same weights,
    # and so the same plan, for the next epoch.
    used = seen.cpu().numpy()
    uses = {
        name: int(used[kind == code].sum()) for code, name in enumerate(names)
    }
    print(
        f"epoch {epoch}: mean loss {float(loss_sum.sum() / seen.sum()):.2f}, uses {uses}"
    )
    mean = (loss_sum / seen.clamp(min=1)).cpu().numpy()
    # Rows not drawn keep their weight. Weights are uses per row: a mean of 1
    # keeps the epoch at n uses.
    weights = np.where(used > 0, mean, weights) + 1e-3
    weights *= n / weights.sum()
