"""Check flow_triton.gpu_augment_triton against flow.gpu_augment_batched (same draws; images within
1 level, flow within 1e-3 relative) over 20 seeds, and time both.  python bench/flow/check_aug_triton.py"""
import sys, os, time
sys.path.insert(0, os.path.expanduser("~/git/forebay/bench/loadbench"))
import numpy as np, torch
from loadbench.loaders.flow import gpu_augment_batched
from loadbench.loaders.flow_triton import gpu_augment_triton
B, H, W = 6, 436, 1024
torch.manual_seed(0)
# smooth-ish natural-like images so hue/sat paths are exercised
y = torch.linspace(0, 1, H, device="cuda")[:, None]; x = torch.linspace(0, 1, W, device="cuda")[None]
base = torch.stack([(255 * (0.5 + 0.5 * torch.sin(7 * x + 3 * y + k))) for k in range(3)], -1)
img1 = (base[None] * torch.rand(B, 1, 1, 3, device="cuda")).clamp(0, 255).round().to(torch.uint8)
img2 = (img1.float() * 0.9 + torch.rand_like(img1.float()) * 20).clamp(0, 255).round().to(torch.uint8)
flow = torch.randn(B, H, W, 2, device="cuda") * 30
worst = 0
for seed in range(20):
    ra = gpu_augment_batched(img1, img2, flow, np.random.default_rng(seed))
    tb = gpu_augment_triton(img1, img2, flow, np.random.default_rng(seed))
    for name, r, t in zip("a b flow valid".split(), ra, tb):
        d = (r - t).abs()
        if name in "ab":
            frac = (d > 0).float().mean().item()
            assert d.max().item() <= 1, (seed, name, d.max().item())
            worst = max(worst, frac)
        elif name == "flow":
            assert d.max().item() <= 1e-3 * max(1, r.abs().max().item()), (seed, name, d.max().item())
        else:
            assert (d > 0).float().mean().item() < 1e-4, (seed, name)
print(f"20 seeds OK: images within 1 level (worst fraction of differing pixels {worst:.2e}); flow within 1e-3 rel")
for fn, name in [(gpu_augment_batched, "torch"), (gpu_augment_triton, "triton")]:
    g = np.random.default_rng(0)
    for _ in range(5): fn(img1, img2, flow, g)
    torch.cuda.synchronize(); t = time.perf_counter(); n = 50
    for _ in range(n): fn(img1, img2, flow, g)
    torch.cuda.synchronize(); dt = (time.perf_counter() - t) / n
    print(f"{name}: {dt*1e3:.2f} ms/batch = {B/dt:.0f} pairs/s")
