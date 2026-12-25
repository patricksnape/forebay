import forebay

# Four random 64 x 64 patches of every image, at the resolution it is stored in.
plan = forebay.Plan(
    forebay.Dataset("data/sized"),
    global_batch_size=8,
    seed=0,
    units=forebay.Patches((64, 64), per_row=4),
)
pipe = forebay.Pipeline(plan, forebay.Image()).to_torch("cuda:0")
for step, batch in pipe.steps():
    print(tuple(batch["image"].shape), batch["image"].dtype)
    print("patch of item 0:", batch["crop"][0].int().tolist())
    break

# Every patch of a grid, half overlapping.
grid = forebay.Patches((64, 64), at=forebay.Grid(stride=32))
plan = forebay.Plan(forebay.Dataset("data/sized"), units=grid)
print(plan.samples(epoch=0), "patches of", len(plan.dataset), "images")
