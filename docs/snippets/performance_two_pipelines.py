# Two experiments in one process on one GPU. Each running pipeline owns its
# threads and buffers, so the two split the machine's threads.
import torch

import forebay
from forebay.host import cores

ds = forebay.Dataset("data/ds")


def pipe(seed: int, threads: int) -> forebay.Pipeline:
    return (
        forebay.Pipeline(
            forebay.Plan(ds, global_batch_size=64, seed=seed), forebay.Image()
        )
        .transform(
            forebay.RandomResizedCrop(224),
            forebay.HFlip(),
            forebay.Normalize((0.5,) * 3, (0.25,) * 3),
        )
        .to_torch(
            "cuda:0",
            tuning=forebay.Tuning(
                loader=forebay.tuning.Loader(threads=threads)
            ),
        )
    )


def used_mb() -> float:
    """The device memory in use, in MB."""
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20


half = max(cores() // 2, 1)
# Experiments A and B have different seeds, so different orders and draws.
a, b = pipe(0, half), pipe(1, half)
# create the CUDA context first: it is not a pipeline's memory
torch.zeros(1, device="cuda")
before = used_mb()
ia = iter(a)
(_, xa) = next(ia)
after_a = used_mb()
ib = iter(b)
(_, xb) = next(ib)
after_b = used_mb()
print(
    f"VRAM held by a running pipeline: A +{after_a - before:.0f} MB, B +{after_b - after_a:.0f} MB (batch 64 at 224)"
)
for _ in range(20):  # one training loop that steps both models
    (_, xa), (_, xb) = next(ia), next(ib)
ia.close(), ib.close()
print("machine threads:", cores())
for name, p in (("A", a), ("B", b)):
    line = [
        x
        for x in p.explain(print_report=False).summary
        if x.startswith("decode:")
    ][0]
    print(
        name, "ran", line.split("; ")[-1].split(" decode")[0], "decode threads"
    )
same_rows = bool((xa["row"] == xb["row"]).all())
assert not same_rows  # (other seeds: other rows)
print("last step, same rows:", same_rows)
