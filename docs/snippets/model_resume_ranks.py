import dataclasses

import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0)


def make(ranks: int, rank: int) -> forebay.Pipeline:
    """Rank `rank` of a `ranks`-GPU run (each rank is its own process in a real
    run)."""
    return (
        forebay.Pipeline(dataclasses.replace(plan, world_size=ranks, rank=rank))
        .image()
        .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
        .to_numpy()
    )


def global_rows(
    ranks: int, steps: int, state: forebay.ResumeState | None = None
) -> list[list[int]]:
    """Each step's global batch: the ranks' slices of the next `steps` steps,
    concatenated."""
    out: list[list[int]] = [[] for _ in range(steps)]
    for r in range(ranks):
        pipe = make(ranks, r)
        if state is not None:
            pipe.load_state_dict(state)
        it = iter(pipe)
        for i in range(steps):
            _step, batch = next(it)
            out[i] += batch["row"].tolist()
        it.close()
    return out


reference = global_rows(1, 6)  # one GPU, six steps, uninterrupted

# Train 3 steps on 8 GPUs, then checkpoint rank 0's state (every rank's names
# the same step).
on_8 = make(8, 0)
it = iter(on_8)
for _ in range(3):
    next(it)
it.close()
state = on_8.state_dict()
print({k: state[k] for k in ("step", "position", "ranks", "rank")})

# Resume on 2 GPUs: the next global batches are the uninterrupted run's steps 3
# to 5.
moved_equal = global_rows(2, 3, state) == reference[3:]
assert moved_equal
print("8 GPUs -> 2 GPUs == uninterrupted:", moved_equal)
