import numpy as np
import torch

import forebay
from forebay.augment import fused, reference

ops = (forebay.RandomScaleCrop((96, 96), scale=(0.0, 0.3)), forebay.HFlip(0.5), forebay.ColorJitter(0.4, 0.4, 0.4, 0.1),
       forebay.RandomGrayscale(0.2), forebay.GaussianBlur(7, (0.5, 2.0), p=0.5), forebay.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
       forebay.RandomErasing(0.5))
torch.manual_seed(0)
x = torch.randint(0, 256, (8, 3, 128, 128), dtype=torch.uint8, device="cuda:0")
positions = np.arange(100, 108)                               # the samples' stream positions

fast = fused(x, ops, seed=0, positions=positions)             # what Pipeline.augment runs: Triton kernels
oracle = reference(x, ops, seed=0, positions=positions)       # torchvision.transforms.v2.functional, op by op
print("max |fused - torchvision| =", (fast - oracle).abs().max().item(), "on values up to", oracle.abs().max().item())

try:                                                          # the order is fixed; wrong order is an error
    forebay.Pipeline(forebay.Plan(forebay.Dataset("data/shapes/ds"), batch=8)).augment(forebay.Normalize(), forebay.ColorJitter(0.4))
except ValueError as e:
    print("ValueError:", e)
