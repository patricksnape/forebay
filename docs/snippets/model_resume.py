import forebay


def make_pipeline() -> forebay.Pipeline:
    plan = forebay.Plan(
        forebay.Dataset("data/ds"), global_batch_size=64, seed=0
    )
    return (
        forebay.Pipeline(plan, forebay.Image())
        .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
        .to_torch("cuda:0")
    )


pipe = make_pipeline()
for step, batch in pipe.steps():
    # ... train on the batch ...
    if step == 2:
        break
state = pipe.state_dict()  # save this with the model
print("saved; the next step is", state["step"])

# Later, in a new process:
pipe = make_pipeline()
pipe.load_state_dict(state)
step, batch = next(pipe.steps())
print("resumed at step", step)
