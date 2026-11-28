import numpy as np
import torch

import forebay as fb
from forebay.augment import fused, reference

ops = (fb.RandomScaleCrop((96, 96), scale=(0.0, 0.3)), fb.HFlip(0.5), fb.ColorJitter(0.4, 0.4, 0.4, 0.1),
       fb.RandomGrayscale(0.2), fb.GaussianBlur(7, (0.5, 2.0), p=0.5), fb.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
       fb.RandomErasing(0.5))
torch.manual_seed(0)
x = torch.randint(0, 256, (8, 3, 128, 128), dtype=torch.uint8, device="cuda:0")
positions = np.arange(100, 108)                               # the samples' stream positions

fast = fused(x, ops, seed=0, positions=positions)             # what Pipeline.augment runs: Triton kernels
oracle = reference(x, ops, seed=0, positions=positions)       # torchvision.transforms.v2.functional, op by op
print("max |fused - torchvision| =", (fast - oracle).abs().max().item(), "on values up to", oracle.abs().max().item())

try:                                                          # the order is fixed; wrong order is an error
    fb.Pipeline(fb.Plan(fb.Dataset("data/shapes/ds"), batch=8)).augment(fb.Normalize(), fb.ColorJitter(0.4))
except ValueError as e:
    print("ValueError:", e)
