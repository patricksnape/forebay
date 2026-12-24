# --8<-- [start:check]
import torch

import forebay

device = "cuda" if torch.cuda.is_available() else "cpu"
plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0)
pipe = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
    .to_torch(device)
)
print(pipe.check(raise_on=None))
# --8<-- [end:check]

# --8<-- [start:memory]
report = pipe.resources()
print("host memory (MB):", round(report.host_total() / 1e6))
if device == "cuda":
    gpu_bytes = report.total(forebay.resources.Place.GPU)
    print("GPU memory (MB):", round(gpu_bytes / 1e6))
# --8<-- [end:memory]

# --8<-- [start:item]
position = pipe.positions_of(5, epochs=[89])[0]
item = pipe.item_at(position)
print("position", position, "step", item["step"], "row", int(item["row"]))
print("image shape:", tuple(item["image"].shape))
# --8<-- [end:item]

# --8<-- [start:batch]
batch = pipe.batch_at(1234)
print("first four rows:", batch["row"][:4].tolist())
same = torch.equal(batch["image"], pipe.batch_at(1234)["image"])
assert same
print("same pixels again:", same)
# --8<-- [end:batch]
