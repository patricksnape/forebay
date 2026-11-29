"""forebay: the same fine-tuning input. Per-subset num_repeats are integer weights (each image that
many uses per epoch); aspect buckets are kohya's resolutions with crop=forebay.Crop.COVER (resize to cover the
bucket, centre trim, flip p 0.5), bucket_of = kohya's assignment (nearest |w/h - bucket w/h|;
forebay's own nearest uses log aspect and agrees on ~99%); captions through .text in kohya's order:
CaptionDropout, TagShuffle(keep 1), TagDropout(keep 1)."""
import numpy as np

import forebay
import reference as K

RESOS = K.make_bucket_resolutions((512, 512), 256, 1024, 64)
REPEATS = {"focus": 3, "base": 1}


def kohya_buckets(attrs):
    W, H = attrs["width"].astype(int), attrs["height"].astype(int)
    return np.asarray([RESOS.index(K.select_bucket(RESOS, w, h)[0]) for w, h in zip(W, H)])


def pipeline(uri: str, batch: int = 8, seed: int = 0, native_buckets: bool = False):
    ds = forebay.Dataset(uri)
    a = forebay.Pipeline(forebay.Plan(ds, batch=1)).image().attributes()
    names = a.names["subset"]
    reps = np.asarray([REPEATS[names[c]] for c in a.values["subset"]], float)
    plan = forebay.Plan(ds, batch=batch, seed=seed, weights=tuple(reps), epoch_size=float(reps.sum()))
    return (forebay.Pipeline(plan)
            .image(size=512, buckets=[(h, w) for w, h in RESOS], crop=forebay.Crop.COVER, flip=True,
                   bucket_of=None if native_buckets else kohya_buckets(a.values).tolist())
            .text("caption", forebay.CaptionDropout(0.05), forebay.TagShuffle(keep=1), forebay.TagDropout(0.1, keep=1)))
