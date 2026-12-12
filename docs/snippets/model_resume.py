from collections.abc import Iterable

import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), global_batch_size=64, seed=0)


def make() -> forebay.Pipeline:
    return (
        forebay.Pipeline(plan)
        .image()
        .transform(forebay.RandomResizedCrop(64), forebay.HFlip())
        .to_torch("cuda:0")
    )


def rows(pipe: Iterable[tuple[int, forebay.Batch]], n: int) -> list[list[int]]:
    """The rows of the next `n` steps of `pipe`."""
    out = []
    for step, batch in pipe:
        out.append(batch["row"].tolist())
        if len(out) == n:
            return out


reference = rows(make(), 6)  # an uninterrupted run

run = make()
rows(run, 3)  # train for 3 steps ...
state = run.state_dict()  # ... and checkpoint
# (plan_fields, left out here, lists what the plan fingerprint covers)
print({k: v for k, v in state.items() if k != "plan_fields"})

resumed = make()  # as in a new process
resumed.load_state_dict(state)
resumed_equal = rows(resumed, 3) == reference[3:]
assert resumed_equal
print("resumed run == uninterrupted run:", resumed_equal)

started_equal = rows(make().steps(start_step=3), 3) == reference[3:]
assert started_equal
print("steps(start_step=3):            ", started_equal)
