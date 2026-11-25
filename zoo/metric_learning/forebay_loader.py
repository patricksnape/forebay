"""The same job in forebay: Balance("label") makes every class equally frequent, PerBatch("label",
k=m) composes each batch of batch / m classes with m rows each, on a window plan (the rule needs
one); epoch_size gives MPerClassSampler's epoch length."""
import forebay as fb


def pipeline(uri: str, m: int, batch: int, epoch_batches: int, seed: int = 0, size: int = 224):
    plan = fb.Plan(fb.Dataset(uri), batch=batch, seed=seed,
                   weights=fb.Balance("label"), rule=fb.PerBatch("label", k=m), epoch_size=epoch_batches * batch,
                   window=fb.Window(reuse=8, pool_mb=256, block_mb=16))
    return fb.Pipeline(plan).image(size=size)
