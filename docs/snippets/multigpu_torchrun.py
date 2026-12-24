import os

import torch

import forebay

size = int(os.environ.get("WORLD_SIZE", "1"))
rank = int(os.environ.get("RANK", "0"))
local_rank = int(os.environ.get("LOCAL_RANK", "0"))
device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"

plan = forebay.Plan(
    forebay.Dataset("data/ds"),
    global_batch_size=8,
    seed=0,
    world_size=size,
    rank=rank,
)
pipe = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
    .to_torch(device)
)
step, batch = next(pipe.steps())
print(f"rank {rank} on {device}, step {step}: {batch['row'].tolist()}")
