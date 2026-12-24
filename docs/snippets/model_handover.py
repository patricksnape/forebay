import torch

import forebay

pipe = (
    forebay.Pipeline(
        forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0),
        forebay.Image(),
    )
    .transform(forebay.RandomResizedCrop(128), forebay.HFlip())
    .to_torch(
        "cuda:0",
        tuning=forebay.Tuning(
            loader=forebay.tuning.Loader(
                threads=4, lookahead=4, max_batches_out=4
            )
        ),
    )
)

total = torch.zeros((), device="cuda:0")
for step, batch in pipe.steps():
    # Queued on this thread's current stream, so no synchronisation is needed.
    total += batch["image"].float().mean()
    if step == 7:
        break
print("checksum", round(total.item(), 3))
stats = pipe.stats()
timed = "wait_ms_mean" in stats
assert timed
print({k: stats[k] for k in ("steps", "samples")}, timed)
