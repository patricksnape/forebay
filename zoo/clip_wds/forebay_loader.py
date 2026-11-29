"""forebay over the same shards (forebay.index.shards: zero-copy byte ranges into the tars):
images (train: random resized crop scale (0.9, 1); eval: resize short side 224 + centre crop),
CLIP normalisation (forebay.augment), captions through .text with open_clip's tokenizer (in 4 processes: on the consumer's thread its 20 ms
per batch capped the baked loader near 9k/s)."""
import forebay

MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def pipeline(root: str, batch: int, train: bool, tokenizer, column: str = "txt", ops=(), shuffle=forebay.Shuffle.GLOBAL,
             tokenize_workers: int = 4):
    p = forebay.Pipeline(forebay.Plan(forebay.Dataset(root), batch=batch, seed=0, shuffle=shuffle))
    if train:
        p = p.image(size=224, scale=(0.9, 1.0), interpolation=forebay.Interpolation.BICUBIC)
    else:
        p = p.image(size=224, crop=forebay.Crop.CENTER, crop_resize=224, interpolation=forebay.Interpolation.BICUBIC)
    return p.augment(forebay.Normalize(MEAN, STD)).text(column, *ops, tokenizer=tokenizer).tuned(forebay.Tuning(text={f"{column}_tokens": forebay.tuning.Text(workers=tokenize_workers)}))
