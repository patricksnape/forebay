"""nanoGPT's batches from forebay: windows of `block_size + 1` ids of the same
`train.bin`, read in place.

forebay reads nanoGPT's `train.bin` as it is (a raw uint16 stream; here the
Megatron shard that `prepare.py` writes, whose `.bin` is that file). A window is
`block_size + 1` consecutive ids, at multiples of `block_size`, every window
once per epoch in a fresh order; `x` and `y` are views of one int64 batch.
"""

import forebay


def pipeline(
    data: str,
    batch: int = 12,
    block_size: int = 1024,
    seed: int = 0,
    blocks: bool = False,
) -> forebay.Pipeline:
    """`data`: the dataset `prepare.py` writes (`OUT/train`). `blocks`: read 1
    MiB blocks of windows (a shuffle within 64 of them) instead of every window
    on its own."""
    shuffle = (
        forebay.Blocks((1 << 20) // ((block_size + 1) * 2), 64)
        if blocks
        else forebay.Shuffle.GLOBAL
    )
    plan = forebay.Plan(
        forebay.Dataset(data),
        global_batch_size=batch,
        seed=seed,
        shuffle=shuffle,
        units=forebay.TokenWindows(block_size),
    )
    return forebay.Pipeline(plan, forebay.Tokens())


def get_batch(pipe_iter):  # noqa: ANN001, ANN201 (nanoGPT's get_batch shape: x, y)
    """The next `(x, y)` from a running pipeline
    (`pipeline(...).to_torch("cuda").steps()`)."""
    _, b = next(pipe_iter)
    t = b["tokens"]
    return t[:, :-1], t[:, 1:]
