# Bucket images for diffusion training { #stable-diffusion-fine-tuning-kohya-sd-scripts-buckets-repeats-captions }

When you fine-tune Stable Diffusion, your images rarely share one shape. kohya's
sd-scripts sort them into *buckets* of similar aspect ratio, so that each batch has a
single size and little is cropped away. They also repeat chosen images and vary the
captions. This example does all three.

## What the original loader does { #what-the-canonical-loader-does }

The original is kohya-ss/sd-scripts at commit 88ff6b5. Its modules import diffusers and
transformers, so `reference.py` copies the functions it needs word for word.

- **Buckets.** `make_bucket_resolutions` makes sizes with an area of 512 x 512 and sides
  from 256 to 1024 in steps of 64. `BucketManager.select_bucket` picks the one with the
  nearest aspect ratio, by `|w/h - bucket w/h|`.
- **Resizing.** `resize_image` makes the image cover its bucket, with cv2's `INTER_AREA`
  to shrink and PIL's Lanczos filter to enlarge. The rest is trimmed evenly around the
  centre.
- **Repeats.** `make_buckets` repeats each image `num_repeats` times. It cuts each bucket
  into `ceil(n / B)` batches, of which the last may be partial. The order of the batches
  is shuffled each epoch.
- **Captions.** `process_caption` applies `caption_dropout`, `keep_tokens`,
  `shuffle_caption` and `caption_tag_dropout`.
- **Flips.** `flip_aug` flips the images.

## The Forebay pipeline

`prepare.py` indexes 4,752 images of COCO val2017 with LVIS labels, in place. The caption
of each image is a list of tags, `"zoo_style, "` followed by its LVIS categories. The
images are in two subsets, `focus` with `num_repeats` of 3 and `base` with 1.

```python
--8<-- "zoo/sd_kohya/forebay_loader.py"
```

**Repeats are weights.** The [`forebay.Plan`][forebay.Plan] gets one whole number per
image. With an epoch size equal to their sum, each image is used that many times per
epoch.

**Buckets are part of the plan.** [`forebay.Buckets(sizes=...)`][forebay.Buckets] takes
kohya's resolutions. By default, Forebay compares aspect ratios on a log scale. Pass `of=`
to give the bucket of each image yourself, as this loader does with kohya's rule.

**The resize takes its size from the bucket.**
`forebay.Resize(None, fit=forebay.Fit.COVER)` makes each image cover its bucket and trims
it at the centre, on the same whole-pixel grid as kohya. `forebay.HFlip` then flips images
at random.

**The captions change each time.** [`forebay.Text`][forebay.Text] applies
[`CaptionDropout`][forebay.text.CaptionDropout], [`TagShuffle`][forebay.text.TagShuffle]
and [`TagDropout`][forebay.text.TagDropout] in kohya's order. `keep=1` leaves the first
tag, `zoo_style`, in place. The draws depend on the plan's seed.

## Checked against the original loader { #checked-against-the-canonical-loader }

`python zoo/sd_kohya/check.py DATA` runs the check.

| | kohya | Forebay |
|---|---|---|
| bucket assignment | | 99.2% native (log aspect), 100% with `of=` |
| batches single-bucket | yes | yes |
| uses per epoch | num_repeats | num_repeats; each bucket's last uses mod B (46) wait for the next epoch |
| batches / epoch | 988 (11 partial) | 977 (all full) |
| batches per bucket (TV) | | 0.007 |
| pixels, shrinking (cv2 area) | | 0.59 mean abs levels (worst 1.6) |
| pixels, enlarging (Lanczos) | | 1.98 (worst 5.3; Forebay uses bilinear) |
| caption dropout | 0.049 | 0.050 |
| tags kept per caption | 6.30 | 6.30 |
| which tag leads after shuffle (TV) | | 0.006 |

A level is a difference of one in an 8-bit pixel value. TV is the total variation distance
between two distributions, and is 0 when they are identical.

## Throughput

The workload is COCO with LVIS tags in 13 buckets, in batches of 8.
See [Performance](../performance/index.md#method) for the timing and memory measurements.

<!-- zoo:rates -->

=== "A100"

    A100 40 GB with 16 CPU cores. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (16 workers) | 1,289/s | 0.54× | 4.86 GiB | 0.05 GiB | 0.91 s |
    | Optimised PyTorch (16 workers) | 2,408/s | 1.00× | 1.52 GiB | 0.07 GiB | 0.75 s |
    | Forebay default | 6,160/s | 2.56× | 1.25 GiB | 0.35 GiB | 0.28 s |
    | Forebay primed | 6,300/s | 2.62× | 1.24 GiB | 0.22 GiB | 0.17 s |

=== "Local Ryzen"

    Ryzen 5 3600 with an RTX 2060 SUPER. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (12 workers) | 311/s | 0.25× | 1.51 GiB | 0.05 GiB | 1.04 s |
    | Optimised PyTorch (12 workers) | 1,265/s | 1.00× | 0.45 GiB | 0.07 GiB | 0.51 s |
    | Forebay default | 4,426/s | 3.50× | 1.25 GiB | 0.31 GiB | 0.54 s |
    | Forebay primed | 4,181/s | 3.31× | 0.35 GiB | 0.22 GiB | 0.15 s |

<!-- /zoo:rates -->

## Caveats

- **Partial batches.** kohya delivers the last partial batch of each bucket. Forebay keeps
  batches full and carries the leftover images into the next epoch.
- **Enlarging.** Forebay enlarges with a bilinear filter, where kohya uses Lanczos.
- **`random_crop`.** kohya's option to trim at a random place is not implemented.
- **Bucket choice.** kohya compares aspect ratios on a linear scale. Without
  `Buckets(of=)`, 99.2% of the images get kohya's bucket.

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
