# --8<-- [start:split]
import forebay

ds = forebay.Dataset("data/ds")


def plan(size: int, rank: int) -> forebay.Plan:
    return forebay.Plan(
        ds, global_batch_size=8, seed=0, world_size=size, rank=rank
    )


def rows(size: int, rank: int, step: int = 0) -> list[int]:
    view = plan(size, rank).view(steps=1, start=step)
    return view.samples["row"].tolist()


full = rows(1, 0)
left, right = rows(2, 0), rows(2, 1)
print("global batch:", full)
print("rank 0:", left)
print("rank 1:", right)
assert left + right == full
# --8<-- [end:split]

# --8<-- [start:compare]
for size in (2, 4):
    for step in range(4):
        parts = [rows(size, rank, step) for rank in range(size)]
        assert [row for part in parts for row in part] == rows(1, 0, step)
        if step == 1:
            print(size, "ranks, step 1:", parts)

try:
    forebay.Plan(
        ds, global_batch_size=10, world_size=4, rank=0
    ).local_batch_size
except ValueError as e:
    print("ValueError:", e)
# --8<-- [end:compare]


# --8<-- [start:devices]
def pipeline(size: int, rank: int) -> forebay.Pipeline:
    return forebay.Pipeline(plan(size, rank), forebay.Image()).transform(
        forebay.Resize(73), forebay.CenterCrop(64)
    )


two = pipeline(1, 0).to_torch(["cuda:0", "cuda:0"])
_, per_device = next(two.steps())
print("shapes:", [tuple(b["image"].shape) for b in per_device])
print("rows:", [b["row"].tolist() for b in per_device])
# --8<-- [end:devices]

# --8<-- [start:resume]
one = pipeline(1, 0).to_torch("cuda:0")
it = one.steps()
for _ in range(3):
    next(it)
state = one.state_dict()
it.close()

resumed = pipeline(4, 1).to_torch("cuda:0")
resumed.load_state_dict(state)
step, batch = next(resumed.steps())
print("global batch at step", step, rows(1, 0, step))
print("rank 1 of 4:", batch["row"].tolist())
assert step == 3
assert batch["row"].tolist() == rows(1, 0, step)[2:4]
# --8<-- [end:resume]
