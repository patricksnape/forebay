"""forebay through its Python API, the same contract as the other image loaders: uint8 [B, 3, 224, 224] and labels
on the GPU (torch tensors, or JAX arrays). The dataset is indexed in place (forebay.index.files) or primed."""


def _pipe(uri: str, batch: int, threads: int | None):
    import forebay

    plan = forebay.Plan(forebay.Dataset(uri), batch=batch, seed=0)
    pipe = forebay.Pipeline(plan).image().transform(forebay.RandomResizedCrop(224), forebay.HFlip())
    if threads:
        pipe = pipe.tuned(forebay.Tuning(loader=forebay.tuning.Loader(threads=threads)))
    return pipe


def forebay(uri: str, batch: int = 256, threads: int | None = None):
    """PyTorch."""
    for _, b in _pipe(uri, batch, threads).to_torch("cuda:0"):
        yield b["image"], b["label"]


def forebay_jax(uri: str, batch: int = 256, threads: int | None = None):
    """JAX: jax.Arrays on the GPU."""
    for _, b in _pipe(uri, batch, threads).to_jax(0):
        yield b["image"], b["label"]
