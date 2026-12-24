import forebay


def make_pipeline(world_size: int, rank: int) -> forebay.Pipeline:
    plan = forebay.Plan(
        forebay.Dataset("data/ds"),
        global_batch_size=64,
        seed=0,
        world_size=world_size,
        rank=rank,
    )
    return (
        forebay.Pipeline(plan, forebay.Image())
        .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
        .to_numpy()
    )


# Rank 0 of 8 trains on steps 0 to 2 and saves its state.
pipe = make_pipeline(world_size=8, rank=0)
for step, batch in pipe.steps():
    if step == 2:
        break
state = pipe.state_dict()
print("8 ranks:", len(batch["row"]), "samples each; stopped after step", step)

# Every rank of a 2-GPU run loads that same state.
for rank in range(2):
    pipe = make_pipeline(world_size=2, rank=rank)
    pipe.load_state_dict(state)
    step, batch = next(pipe.steps())
    print(f"rank {rank} of 2: {len(batch['row'])} samples, from step {step}")
