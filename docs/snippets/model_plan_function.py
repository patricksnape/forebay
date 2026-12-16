import forebay

ds = forebay.Dataset("data/ds")


def step_rows(
    seed: int = 0,
    world_size: int = 1,
    rank: int = 0,
    batch: int = 64,
    steps: int = 3,
    start: int | None = None,
) -> list[list[int]]:
    """The rows of each of `steps` steps from `start`, planned: nothing is read
    or decoded."""
    pipe = (
        forebay.Pipeline(
            forebay.Plan(
                ds,
                global_batch_size=batch,
                seed=seed,
                world_size=world_size,
                rank=rank,
            )
        )
        .image()
        .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
    )
    s = pipe.plan_view(steps=steps, start=start).samples
    return [
        s["row"][s["step"] == t].tolist()
        for t in range(s["step"].min(), s["step"].max() + 1)
    ]


a = step_rows()
same_steps = a == step_rows()
assert same_steps
print("same arguments, same steps:", same_steps)
other_order = a != step_rows(seed=1)
assert other_order
print("another seed, another order:", other_order)
on_its_own = a[2] == step_rows(start=2, steps=1)[0]
assert on_its_own
print("step 2 planned on its own:  ", on_its_own)

# Whatever the number of ranks, the global batch is the concatenation of the
# ranks' slices.
for size in (2, 4):
    ranks = [step_rows(world_size=size, rank=r) for r in range(size)]
    merged = [sum((ranks[r][t] for r in range(size)), []) for t in range(3)]
    merged_equal = merged == a
    assert merged_equal
    print(
        f"{size} ranks: local batch {len(ranks[0][0])}, concatenated == 1-rank batches:",
        merged_equal,
    )
