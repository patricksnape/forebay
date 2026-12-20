"""Megatron's GPT samples from forebay: windows of the same `.bin` / `.idx`,
read in place, with positions that restart in each document and no loss after an
end-of-document id."""

import forebay

EOD = 50256


def pipeline(
    data: str, batch: int = 8, seq: int = 1024, seed: int = 1234
) -> forebay.Pipeline:
    """`data`: the dataset of the Megatron shard (`zoo/lm_nanogpt/prepare.py`'s
    `OUT/train`)."""
    plan = forebay.Plan(
        forebay.Dataset(data),
        global_batch_size=batch,
        seed=seed,
        units=forebay.TokenWindows(seq),
    )
    return forebay.Pipeline(
        plan,
        forebay.Tokens(
            loss_mask=True,
            documents=forebay.Documents(position_ids=True, eos=EOD),
        ),
    )


def megatron_batch(b: dict) -> dict:
    """A forebay batch in Megatron's keys: tokens, labels, loss_mask,
    position_ids."""
    t = b["tokens"]
    return {
        "tokens": t[:, :-1],
        "labels": t[:, 1:],
        "loss_mask": b["loss_mask"],
        "position_ids": b["position_ids"],
    }
