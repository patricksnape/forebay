# Stable Diffusion fine-tuning: kohya sd-scripts (buckets, repeats, captions)

## What the canonical loader does
The canonical loader is kohya-ss/sd-scripts at commit 88ff6b5. `reference.py` ports it verbatim, because its modules import diffusers and transformers.

- `make_bucket_resolutions` makes buckets of 512^2 area, with sides from 256 to 1024 in steps of 64.
- `BucketManager.select_bucket` picks the bucket with the nearest aspect ratio, by `|w/h - bucket w/h|`. `resize_image` resizes the image to cover the bucket, with cv2 `INTER_AREA` when shrinking and PIL Lanczos when enlarging, and the image is trimmed at the centre.
- `make_buckets` repeats each image `num_repeats` times and cuts each bucket into `ceil(n / B)` chunks, the last one partial. The chunk order is shuffled per epoch.
- `process_caption` applies `caption_dropout`, `keep_tokens`, `shuffle_caption` and `caption_tag_dropout`, and `flip_aug` flips the images.

## The forebay pipeline
`prepare.py` indexes COCO val2017 (4,752 images with LVIS labels) in place. It writes a tag caption for each image, `"zoo_style, "` followed by its LVIS categories, and two subsets: `focus` with `num_repeats` 3 and `base` with 1.

```python
--8<-- "zoo/sd_kohya/forebay_loader.py"
```

- Repeats are integer weights on the [`forebay.Plan`][forebay.Plan]. Each image gets that many uses per epoch, and the epoch size is their sum.
- `Plan(batching=forebay.Buckets(sizes=...))` takes kohya's resolutions as aspect buckets, read by [`forebay.Image`][forebay.Image], and `forebay.Resize(None, fit=forebay.Fit.COVER)` opens the transform chain. It resizes each image to cover its bucket, trims it at the centre on kohya's whole-pixel grid, and flips it horizontally at random. Passing `Buckets(of=)` gives kohya's own assignment. Without it, forebay picks the bucket by log aspect distance.
- [`forebay.Text`][forebay.Text] applies [`CaptionDropout`][forebay.text.CaptionDropout], [`TagShuffle`][forebay.text.TagShuffle] and [`TagDropout`][forebay.text.TagDropout] in kohya's order, each keyed by the plan seed.

## Checked against the canonical loader
`python zoo/sd_kohya/check.py DATA` runs the check.

| | kohya | forebay |
|---|---|---|
| bucket assignment | | 99.2% native (log aspect), 100% with `of=` |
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
The workload is COCO with LVIS tags in 13 buckets, at batch 8. Figures are samples/s in steady state, the median of alternating runs, on an A100-SXM4-80GB with 16 CPU cores and 64 GiB of RAM (Modal) and the data in the page cache. "As-is" is forebay on the data as it is, indexed in place with default settings. "Primed + tuned" is forebay on data prepared with [`prime_for`][forebay.priming.prime_for], with settings from [`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

| loader | rate | vs canonical | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| kohya dataset (workers 12) | 606/s |  | 1.5 GB | 0.0 GB | 1.05 s |
| forebay as-is (JPEGs in place) | 5,635/s | x9.3 | 1.2 GB | 0.2 GB | 0.34 s |
| forebay primed + tuned | 6,369/s | x10.5 | 0.3 GB | 0.0 GB | 0.08 s |

JPEG decode on the CPU is the limit as-is (12 of 16 cores); primed, the GPU is 74% busy.

## Caveats
- kohya emits each bucket's last partial batch. forebay keeps batches full and carries the leftovers into the next epoch.
- Enlarging uses bilinear, where kohya uses Lanczos. `random_crop` (a random trim) is not implemented.
- forebay's native bucket choice uses log aspect distance, where kohya's is linear. Pass `Buckets(of=)` for kohya's exact assignment.

## Upstream
[kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts/tree/88ff6b5391e89822d0463df8769591273d0d28b1) at commit `88ff6b5391e89822d0463df8769591273d0d28b1` (v0.13.1).

- The "upstream default" row runs a port of its pure functions: the library imports diffusers and the model code.
- Upstream's own machine settings: 8 workers, capped at the CPUs; they do not persist, batches are not pinned. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| bucket choice | [`library/dataset.py`, line 326](https://github.com/kohya-ss/sd-scripts/blob/88ff6b5391e89822d0463df8769591273d0d28b1/library/dataset.py#L326-L386) |
| buckets and their batches | [`library/dataset.py`, line 737](https://github.com/kohya-ss/sd-scripts/blob/88ff6b5391e89822d0463df8769591273d0d28b1/library/dataset.py#L737-L834) |
| captions | [`library/dataset.py`, line 626](https://github.com/kohya-ss/sd-scripts/blob/88ff6b5391e89822d0463df8769591273d0d28b1/library/dataset.py#L626-L731) |
| batches, `__getitem__` | [`library/dataset.py`, line 1153](https://github.com/kohya-ss/sd-scripts/blob/88ff6b5391e89822d0463df8769591273d0d28b1/library/dataset.py#L1153-L1425) |
| image reading (Pillow) | [`library/utils.py`, line 188](https://github.com/kohya-ss/sd-scripts/blob/88ff6b5391e89822d0463df8769591273d0d28b1/library/utils.py#L188-L201) |
| resize and crop | [`library/utils.py`, line 224](https://github.com/kohya-ss/sd-scripts/blob/88ff6b5391e89822d0463df8769591273d0d28b1/library/utils.py#L224-L252) |
| resize filters | [`library/utils.py`, line 274](https://github.com/kohya-ss/sd-scripts/blob/88ff6b5391e89822d0463df8769591273d0d28b1/library/utils.py#L274-L322) |
| `DataLoader` | [`train_network.py`, line 1309](https://github.com/kohya-ss/sd-scripts/blob/88ff6b5391e89822d0463df8769591273d0d28b1/train_network.py#L1309-L1316) |
| workers | [`library/args.py`, line 347](https://github.com/kohya-ss/sd-scripts/blob/88ff6b5391e89822d0463df8769591273d0d28b1/library/args.py#L347-L349) |

Where our loader differs from upstream's:

- the captions are delivered as strings: tokenizing is left to the step, in every row
- latents are not cached: this entry measures the image path
- pinned batches; the bucket batches run on without a restart of the workers between epochs
