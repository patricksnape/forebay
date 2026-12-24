# SD fine-tuning: kohya sd-scripts (aspect buckets, repeats, caption ops, flip)

## Original loader

kohya-ss/sd-scripts 88ff6b5, ported verbatim in `reference.py` because its modules import
diffusers and transformers: make_bucket_resolutions (512^2 area, 256-1024, steps 64),
BucketManager.select_bucket (nearest |w/h - bucket w/h|, resize to cover), resize_image (cv2
INTER_AREA shrinking, PIL Lanczos enlarging) + centre trim, make_buckets (num_repeats per image,
each bucket cut into ceil(n / B) chunks, last one partial; chunk order shuffled per epoch),
process_caption (caption_dropout, keep_tokens, shuffle_caption, caption_tag_dropout), flip_aug.

## Forebay pipeline

Integer `weights` (repeats), `Plan(batching=forebay.Buckets(sizes=kohya's resolutions, of=kohya's assignment))`, `forebay.Image()`,
`forebay.Text("caption", CaptionDropout(0.05), TagShuffle(keep=1), TagDropout(0.1, keep=1))`,
`.transform(forebay.Resize(None, fit=forebay.Fit.COVER), forebay.HFlip())`.

## Data

`prepare.py`: COCO val2017 (4,752 images with LVIS labels) indexed in place, a tag caption
per image ("zoo_style, " + its LVIS categories), subsets focus (num_repeats 3) / base (1).

## Check

`python zoo/sd_kohya/check.py DATA`:

| | kohya | Forebay |
|---|---|---|
| bucket assignment | | 99.2% native (log aspect), 100% with `Buckets(of=)` |
| batches single-bucket | yes | yes |
| uses per epoch | num_repeats | num_repeats; each bucket's last uses mod B (46) wait for the next epoch |
| batches / epoch | 988 (11 partial) | 977 (all full) |
| batches per bucket (TV) | | 0.007 |
| pixels, shrinking (cv2 area) | | 0.59 mean abs levels (worst 1.6) |
| pixels, enlarging (Lanczos) | | 1.98 (worst 5.3; Forebay bilinear) |
| caption dropout | 0.049 | 0.050 |
| tags kept per caption | 6.30 | 6.30 |
| which tag leads after shuffle (TV) | | 0.006 |

## Throughput

`python zoo/sd_kohya/bench.py DATA_DIR` compares the loaders.
[Performance](../../docs/performance/index.md) has the results.

## Differences

- kohya emits each bucket's last partial batch. Forebay keeps batches full and carries the leftovers into the next epoch.
- Forebay's own bucket choice uses the log aspect distance, kohya's the linear one. `Buckets(of=)` takes kohya's exactly.
- Enlarging uses bilinear, kohya Lanczos. There is no random trim (`random_crop`).
- `forebay.Resize(None, fit=forebay.Fit.COVER)` resizes on kohya's whole-pixel grid: int(x + 0.5) sizes and a
  (resized - out) // 2 trim.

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
