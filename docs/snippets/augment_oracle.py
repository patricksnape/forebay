import numpy as np
import torch

import forebay
from forebay.augment import fused, reference

ops = (
    forebay.RandomScaleCrop((96, 96), scale=(0.0, 0.3)),
    forebay.HFlip(0.5),
    forebay.ColorJitter(0.4, 0.4, 0.4, 0.1),
    forebay.RandomGrayscale(0.2),
    forebay.GaussianBlur(7, (0.5, 2.0), p=0.5),
    forebay.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    forebay.RandomErasing(0.5),
)
torch.manual_seed(0)
x = torch.randint(0, 256, (8, 3, 128, 128), dtype=torch.uint8, device="cuda:0")
# The samples' draw keys (batch["draw"]: their stream positions, per use).
draws = np.arange(100, 108)

fast = fused(x, ops, seed=0, draw_keys=draws)  # the Triton kernels that Pipeline.transform runs
# The reference runs torchvision.transforms.v2.functional, op by op.
oracle = reference(x, ops, seed=0, draw_keys=draws)
print(
    "max |fused - torchvision| =",
    (fast - oracle).abs().max().item(),
    "on values up to",
    oracle.abs().max().item(),
)

# The ops run in a fixed order, and passing them out of order is an error.
try:
    forebay.Pipeline(
        forebay.Plan(forebay.Dataset("data/shapes/ds"), global_batch_size=8)
    ).transform(forebay.Normalize(), forebay.ColorJitter(0.4))
except ValueError as e:
    print("ValueError:", e)
