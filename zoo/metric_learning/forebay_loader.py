"""The same job in forebay: Balance("label") makes every class equally frequent, PerBatch("label",
k=m) composes each batch of batch / m classes with m rows each, on a window plan (the rule needs
one); epoch_size gives MPerClassSampler's epoch length."""
import forebay


def pipeline(uri: str, m: int, batch: int, epoch_batches: int, seed: int = 0, size: int = 224):
    plan = forebay.Plan(forebay.Dataset(uri), batch=batch, seed=seed,
                   weights=forebay.Balance("label"), rule=forebay.PerBatch("label", k=m), epoch_size=epoch_batches * batch,
                   window=forebay.Window(reuse=8, pool_mb=256, block_mb=16))
    return forebay.Pipeline(plan).image(size=size)
