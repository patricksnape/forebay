"""forebay over the same shards (forebay.tools.index_shards: zero-copy byte ranges into the tars):
images (train: random resized crop scale (0.9, 1); eval: resize short side 224 + centre crop),
CLIP normalisation (forebay.augment), captions through .text with open_clip's tokenizer (in 4 processes: on the consumer's thread its 20 ms
per batch capped the baked loader near 9k/s)."""
import forebay as fb

MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def pipeline(root: str, batch: int, train: bool, tokenizer, column: str = "txt", ops=(), shuffle=fb.Shuffle.GLOBAL,
             tokenize_workers: int = 4):
    p = fb.Pipeline(fb.Plan(fb.Dataset(root), batch=batch, seed=0, shuffle=shuffle))
    if train:
        p = p.image(size=224, scale=(0.9, 1.0), interpolation=fb.Interpolation.BICUBIC)
    else:
        p = p.image(size=224, crop=fb.Crop.CENTER, crop_resize=224, interpolation=fb.Interpolation.BICUBIC)
    return p.augment(fb.Normalize(MEAN, STD)).text(column, *ops, tokenizer=tokenizer, workers=tokenize_workers)
