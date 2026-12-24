import os
import subprocess

import torch

import forebay


def rss_mb() -> int:
    """This process's resident set on the host, in MB."""
    return forebay.host.rss_bytes() >> 20


def gpu_mb() -> int:
    """The device memory the driver attributes to this process, its CUDA context
    included, in MB."""
    out = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
    ).stdout
    return sum(
        int(line.split(",")[1])
        for line in out.splitlines()
        if int(line.split(",")[0]) == os.getpid()
    )


# Create torch's CUDA context first, so that it is not counted below.
torch.zeros(1, device="cuda")
rss0, gpu0 = rss_mb(), gpu_mb()

plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=128, seed=0)
pipe = (
    forebay.Pipeline(plan, forebay.Image())
    .transform(
        forebay.RandomResizedCrop(224),
        forebay.HFlip(),
        forebay.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    )
    .to_torch("cuda:0")
)
for step, batch in pipe.steps():
    if step == 30:
        break
torch.cuda.synchronize()

print(
    f"one batch: {batch['image'].nbytes >> 20} MB ({tuple(batch['image'].shape)} {batch['image'].dtype})"
)
print(f"host RSS      +{rss_mb() - rss0} MB")
print(f"GPU (driver)  +{gpu_mb() - gpu0} MB")
