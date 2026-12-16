from typing import Any

import forebay

ds = forebay.Dataset("data/imb")
# Batch rules compose batches from a resident pool, so these plans read through
# a window.
window = forebay.StorageWindow(reuse=4, pool_mb=4, block_mb=1)


def batches(
    rule: forebay.Rule | None, batch: int = 16, steps: int = 3, **plan: Any
) -> None:
    """Print the groups, origins and kinds in each of the first `steps` batches
    under `rule`."""
    pipe = (
        forebay.Pipeline(
            forebay.Plan(
                ds,
                global_batch_size=batch,
                seed=0,
                rule=rule,
                window=window,
                **plan,
            )
        )
        .image()
        .transform(forebay.RandomResizedCrop(16), forebay.HFlip())
    )
    v = pipe.plan_view(steps=steps, columns=["kind", "group", "origin"])
    s = v.samples
    for t in range(steps):
        m = s["step"] == t
        kinds = [v.names["kind"][i] for i in s["kind"][m]]
        print(
            f"  step {t}: {len(set(s['group'][m]))} groups, origins {sorted({v.names['origin'][i] for i in s['origin'][m]})}, "
            + " ".join(f"{k} x{kinds.count(k)}" for k in sorted(set(kinds)))
        )


print("no rule: groups repeat within a batch")
batches(None)
print("Distinct('group'): 16 rows, 16 different groups")
batches(forebay.Distinct("group"))
print("PerBatch('kind', k=4) with Balance('kind'): 4 classes x 4 rows")
batches(forebay.PerBatch("kind", k=4), weights=forebay.Balance("kind"))
print("Homogeneous('origin'): one origin per batch")
batches(forebay.Homogeneous("origin"), steps=6)
