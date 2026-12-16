"""MPerClassSampler's batches for metric learning, loaded with forebay.

`forebay.Balance("label")` makes every class equally frequent, and
`forebay.PerBatch("label", k=m)` fills each batch with `batch / m` classes of
`m` rows each. The rule needs a window plan. `epoch_size` makes an epoch as long
as MPerClassSampler's.
"""

import forebay


def pipeline(
    uri: str,
    m: int,
    batch: int,
    epoch_batches: int,
    seed: int = 0,
    size: int = 224,
) -> forebay.Pipeline:
    plan = forebay.Plan(
        forebay.Dataset(uri),
        global_batch_size=batch,
        seed=seed,
        weights=forebay.Balance("label"),
        rule=forebay.PerBatch("label", k=m),
        epoch_size=epoch_batches * batch,
        window=forebay.StorageWindow(reuse=8, pool_mb=256, block_mb=16),
    )
    return (
        forebay.Pipeline(plan)
        .image()
        .transform(forebay.RandomResizedCrop(size), forebay.HFlip())
    )
