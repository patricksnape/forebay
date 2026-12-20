"""OpenCLIP's image-text training input, loaded with forebay over the same
webdataset shards.

`forebay.index.shards` indexes the tars in place, so each sample is a byte range
into a shard. The image engine makes OpenCLIP's crop (a random resized crop for
training, a short-side resize and centre crop for evaluation), `.transform`
applies CLIP's normalisation, and the `forebay.Text` source tokenizes the
captions with open_clip's tokenizer.
"""

from collections.abc import Callable, Sequence
from typing import Any

import forebay

MEAN, STD = (
    (0.48145466, 0.4578275, 0.40821073),
    (0.26862954, 0.26130258, 0.27577711),
)


def pipeline(
    root: str,
    batch: int,
    train: bool,
    tokenizer: Callable[[Sequence[str]], Any] | forebay.text.Tokenizer | None,
    column: str = "txt",
    ops: Sequence[forebay.text.TextOp] = (),
    shuffle: forebay.Shuffle = forebay.Shuffle.GLOBAL,
    tokenize_workers: int = 4,
) -> forebay.Pipeline:
    p = forebay.Pipeline(
        forebay.Plan(
            forebay.Dataset(root),
            global_batch_size=batch,
            seed=0,
            shuffle=shuffle,
        ),
        forebay.Image(),
        forebay.Text(column, *ops, tokenizer=tokenizer),
    )
    if train:
        p = p.transform(
            forebay.RandomResizedCrop(
                224,
                scale=(0.9, 1.0),
                interpolation=forebay.Interpolation.BICUBIC,
            ),
            forebay.HFlip(),
        )
    else:
        p = p.transform(
            forebay.Resize(224, interpolation=forebay.Interpolation.BICUBIC),
            forebay.CenterCrop(224),
        )
    p = p.transform(forebay.Normalize(MEAN, STD))
    if tokenizer is None:  # (the captions as text, not tokenized)
        return p
    # The tokenizer runs in worker processes. On the consumer's thread its 20 ms
    # per batch capped the primed loader near 9k samples/s.
    return p.tuned(
        forebay.Tuning(
            text={
                forebay.keys.tokens_of(column): forebay.tuning.Text(
                    workers=tokenize_workers
                )
            }
        )
    )
