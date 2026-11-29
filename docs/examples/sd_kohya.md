# Stable Diffusion fine-tuning: kohya sd-scripts (buckets, repeats, captions)

## What the canonical loader does
kohya-ss/sd-scripts (commit 88ff6b5, ported verbatim in `reference.py` because its modules import diffusers / transformers).

- `make_bucket_resolutions`: 512^2 area, sides 256-1024, step 64.
- `BucketManager.select_bucket`: nearest `|w/h - bucket w/h|`; the image is resized to cover the bucket (`resize_image`: cv2 `INTER_AREA` shrinking, PIL Lanczos enlarging) and trimmed at the centre.
- `make_buckets`: `num_repeats` per image, each bucket cut into `ceil(n / B)` chunks (the last one partial), chunk order shuffled per epoch.
- `process_caption`: `caption_dropout`, `keep_tokens`, `shuffle_caption`, `caption_tag_dropout`; `flip_aug`.

## The forebay pipeline
Data: `prepare.py` indexes COCO val2017 (4,752 images with LVIS labels) in place, writes a tag caption per image (`"zoo_style, "` + its LVIS categories), and two subsets: `focus` (`num_repeats` 3) and `base` (1).

```python
--8<-- "zoo/sd_kohya/forebay_loader.py"
```

- Repeats are integer `weights` on the [`forebay.Plan`][forebay.Plan]: each image gets that many uses per epoch (`epoch_size` = their sum).
- [`Pipeline.image`][forebay.Pipeline.image] with `buckets=` (kohya's resolutions) and [`crop=forebay.Crop.COVER`][forebay.options.Crop]: resize to cover, trim at the centre on kohya's whole-pixel grid, flip with `flip=True`. `bucket_of=` passes kohya's assignment; without it forebay picks the bucket by log aspect distance.
- [`Pipeline.text`][forebay.Pipeline.text] applies [`CaptionDropout`][forebay.CaptionDropout], [`TagShuffle`][forebay.TagShuffle] and [`TagDropout`][forebay.TagDropout] in kohya's order, each keyed by the plan seed.

## Checked against the canonical loader
`python zoo/sd_kohya/check.py DATA`.

| | kohya | forebay |
|---|---|---|
| bucket assignment | | 99.2% native (log aspect), 100% with `bucket_of` |
| batches single-bucket | yes | yes |
| uses per epoch | num_repeats | num_repeats; each bucket's last uses mod B (46) wait for the next epoch |
| batches / epoch | 988 (11 partial) | 977 (all full) |
| batches per bucket (TV) | | 0.007 |
| pixels, shrinking (cv2 area) | | 0.59 mean abs levels (worst 1.6) |
| pixels, enlarging (Lanczos) | | 1.98 (worst 5.3; forebay uses bilinear) |
| caption dropout | 0.049 | 0.050 |
| tags kept per caption | 6.30 | 6.30 |
| which tag leads after shuffle (TV) | | 0.006 |

## Throughput
COCO + LVIS tags, 13 buckets, batch 8. Measured on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads), data in the page cache, samples/s in steady state (median of alternating runs). "As-is" is forebay on the data as it is (indexed in place, default settings); "baked + tuned" is forebay on data prepared with [`bake_for`][forebay.bake_for] and settings from [`tune`][forebay.tune]. Method: [Performance](../performance/index.md).

| canonical (kohya dataset, 8 workers) | as-is | baked + tuned |
|---|---|---|
| 346/s | 2,582/s (x7.5) | 5,334/s (x15.4; JPEG baked at 736) |

JPEG decode on the CPU is the limit.

## Caveats
- kohya emits each bucket's last partial batch; forebay keeps batches full and carries the leftovers into the next epoch.
- Enlarging uses bilinear (kohya: Lanczos). `random_crop` (random trim) is not implemented.
- forebay's native bucket choice uses log aspect distance (kohya: linear); pass `bucket_of` for kohya's exact assignment.
