import numpy as np

import forebay

ds = forebay.Dataset("data/imb")  # 400 images: cat 240, dog 100, fox 50, owl 10


def owls(weights: object, steps: int = 6) -> None:
    """Print the owls in each batch of 40, from the plan alone."""
    plan = forebay.Plan(ds, global_batch_size=40, seed=0, weights=weights)
    v = plan.view(steps=steps, columns=["kind"])
    owl = v.names["kind"].index("owl")
    per_step = np.bincount(
        v.samples["step"][v.samples["kind"] == owl], minlength=steps
    )
    print(" ".join(f"{n:2d}" for n in per_step))


quarter = {"owl": 0.25}
print("even spread:   ", end="")
owls(forebay.Mixture("kind", proportion=quarter))
print("random spread: ", end="")
owls(forebay.Mixture("kind", proportion=quarter, spread=forebay.Spread.RANDOM))
print("10% owls, then 50% from step 3: ", end="")
owls(
    forebay.Schedule(
        {
            0: forebay.Mixture("kind", proportion={"owl": 0.1}),
            3: forebay.Mixture("kind", proportion={"owl": 0.5}),
        }
    )
)
