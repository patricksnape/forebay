"""kohya sd-scripts aspect-ratio bucketing and caption processing, ported verbatim (the library's
modules import diffusers / transformers; these functions are pure):
- library/model_util.py make_bucket_resolutions; library/dataset.py BucketManager.select_bucket
  (upscaling allowed: nearest aspect ratio among the predefined resolutions, resized to cover,
  then trimmed: centre, or random with random_crop);
- BaseDataset.make_buckets: each image num_repeats times in its bucket; each bucket cut into
  ceil(len / batch) chunks (the last one partial); shuffle_buckets: random.seed(seed + epoch),
  chunk order and each bucket shuffled;
- process_caption: caption_dropout_rate first (the whole caption ""), then keep_tokens fixed,
  shuffle_caption shuffles the rest, caption_tag_dropout_rate drops from the rest; joined ", ".
https://github.com/kohya-ss/sd-scripts (88ff6b5)

Upstream (README.md links each line, and says where this differs):
https://github.com/kohya-ss/sd-scripts/tree/88ff6b5391e89822d0463df8769591273d0d28b1
"""
import math
import random

import numpy as np


def make_bucket_resolutions(max_reso, min_size=256, max_size=1024, divisible=64):
    max_width, max_height = max_reso
    max_area = max_width * max_height
    resos = set()
    width = int(math.sqrt(max_area) // divisible) * divisible
    resos.add((width, width))
    width = min_size
    while width <= max_size:
        height = min(max_size, int((max_area // width) // divisible) * divisible)
        if height >= min_size:
            resos.add((width, height))
            resos.add((height, width))
        width += divisible
    resos = list(resos)
    resos.sort()
    return resos


def select_bucket(resos, image_width, image_height):
    """(bucket (w, h), resized (w, h))."""
    ars = np.array([w / h for w, h in resos])
    aspect_ratio = image_width / image_height
    reso = (image_width, image_height)
    if reso not in set(resos):
        reso = resos[np.abs(ars - aspect_ratio).argmin()]
    ar_reso = reso[0] / reso[1]
    scale = reso[1] / image_height if aspect_ratio > ar_reso else reso[0] / image_width
    return reso, (int(image_width * scale + 0.5), int(image_height * scale + 0.5))


def crop_box(bucket, resized, image_size, random_crop=False, rng=random):
    """The trimmed region in source pixels (x0, y0, w, h) of trim_and_resize_if_required."""
    (bw, bh), (rw, rh), (iw, ih) = bucket, resized, image_size
    px = (rw - bw) // 2 if not random_crop else rng.randint(0, rw - bw)
    py = (rh - bh) // 2 if not random_crop else rng.randint(0, rh - bh)
    sx, sy = iw / rw, ih / rh
    return (px * sx, py * sy, bw * sx, bh * sy)


def epoch_batches(buckets_of, repeats, batch, seed, epoch):
    """kohya's batches of one epoch: [(bucket, [image index, ...]), ...]."""
    bucket_ids = sorted(set(buckets_of))
    buckets = {b: [] for b in bucket_ids}
    for i, b in enumerate(buckets_of):
        buckets[b].extend([i] * repeats[i])
    index = [(b, k) for b in bucket_ids for k in range(math.ceil(len(buckets[b]) / batch))]
    random.seed(seed + epoch)
    random.shuffle(index)
    for b in bucket_ids:
        random.shuffle(buckets[b])
    return [(b, buckets[b][k * batch:(k + 1) * batch]) for b, k in index]


def process_caption(caption, keep_tokens=1, shuffle=True, tag_dropout=0.1, caption_dropout=0.05, rng=random):
    if caption_dropout > 0 and rng.random() < caption_dropout:
        return ""
    tokens = [t.strip() for t in caption.strip().split(",")]
    fixed, flex = tokens[:keep_tokens], tokens[keep_tokens:]
    if shuffle:
        rng.shuffle(flex)
    if tag_dropout > 0:
        flex = [t for t in flex if rng.random() >= tag_dropout]
    return ", ".join(fixed + flex)


def trim_and_resize(img_rgb, bucket, resized):
    """library/utils.py resize_image (cv2 INTER_AREA when shrinking, PIL Lanczos when enlarging) +
    trim_and_resize_if_required (centre trim) on an RGB uint8 array."""
    import cv2
    from PIL import Image

    h, w = img_rgb.shape[:2]
    rw, rh = resized
    if (w, h) != (rw, rh):
        if w >= rw and h >= rh:
            img_rgb = cv2.resize(img_rgb, (rw, rh), interpolation=cv2.INTER_AREA)
        else:
            img_rgb = np.asarray(Image.fromarray(img_rgb).resize((rw, rh), resample=Image.LANCZOS))
    bw, bh = bucket
    x = (rw - bw) // 2
    y = (rh - bh) // 2
    return img_rgb[y:y + bh, x:x + bw]
