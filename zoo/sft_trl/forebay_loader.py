"""TRL's packed SFT samples from forebay: whole records packed best fit
decreasing, with the loss on the completions (the masks
`forebay.ingest.tokenize(prompt=)` wrote), position ids and cu_seqlens per
record."""

import forebay

PAD = 50256  # GPT-2's end-of-text id, TRL's pad token for GPT-2


def pipeline(
    data: str,
    batch: int = 8,
    max_length: int = 1024,
    seed: int = 0,
    blocks: bool = True,
) -> forebay.Pipeline:
    """`data`: prepare.py's OUT. `max_length`: ids per sample (TRL's
    `max_length`). `blocks`: pack pools of 1,000 records, read 10 at a time (as
    TRL packs each `map` batch of 1,000); else pack the whole epoch."""
    shuffle = forebay.Blocks(10, 100) if blocks else forebay.Shuffle.GLOBAL
    plan = forebay.Plan(
        forebay.Dataset(data),
        global_batch_size=batch,
        seed=seed,
        shuffle=shuffle,
        units=forebay.TokenWindows(
            max_length - 1, packing=forebay.DocumentPacking(pad_id=PAD)
        ),
    )
    return forebay.Pipeline(
        plan,
        forebay.Tokens(
            loss_mask=True,
            documents=forebay.Documents(cu_seqlens=True, position_ids=True),
        ),
    )
