import forebay

ds = forebay.Dataset("data/ds")


def step_rows(seed=0, rank=(1, 0), batch=64, steps=3, start=None):
    """Rows of each of the first `steps` steps: planned, nothing is read or decoded."""
    pipe = forebay.Pipeline(forebay.Plan(ds, batch=batch, seed=seed, rank=rank)).image(size=64)
    s = pipe.plan_view(steps=steps, start=start).samples
    return [s["row"][s["step"] == t].tolist() for t in range(s["step"].min(), s["step"].max() + 1)]


a = step_rows()
print("same arguments, same steps:", a == step_rows())
print("another seed, another order:", a != step_rows(seed=1))
print("step 2 planned on its own:  ", a[2] == step_rows(start=2, steps=1)[0])

# The global batch is the concatenation of the ranks' slices, whatever the number of ranks.
for size in (2, 4):
    ranks = [step_rows(rank=(size, r)) for r in range(size)]
    merged = [sum((ranks[r][t] for r in range(size)), []) for t in range(3)]
    print(f"{size} ranks: local batch {len(ranks[0][0])}, concatenated == 1-rank batches:", merged == a)
