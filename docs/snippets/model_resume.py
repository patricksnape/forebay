import forebay

plan = forebay.Plan(forebay.Dataset("data/ds"), batch=64, seed=0)


def make():
    return forebay.Pipeline(plan).image(size=64).to_torch("cuda:0")


def rows(pipe, n):
    out = []
    for step, batch in pipe:
        out.append(list(batch["row"]))
        if len(out) == n:
            return out


reference = rows(make(), 6)            # an uninterrupted run

run = make()
rows(run, 3)                            # train 3 steps ...
state = run.state_dict()                # ... and checkpoint
print(state)

resumed = make()                        # a new process
resumed.load_state_dict(state)
print("resumed run == uninterrupted run:", rows(resumed, 3) == reference[3:])

print("iter(start_step=3):             ", rows(make().iter(start_step=3), 3) == reference[3:])
