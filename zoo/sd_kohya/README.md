# SD fine-tuning: kohya sd-scripts (aspect buckets, repeats, caption ops, flip)

Canonical (kohya-ss/sd-scripts 88ff6b5, ported verbatim in reference.py: its modules import
diffusers / transformers): make_bucket_resolutions (512^2 area, 256-1024, steps 64),
BucketManager.select_bucket (nearest |w/h - bucket w/h|, resize to cover), resize_image (cv2
INTER_AREA shrinking, PIL Lanczos enlarging) + centre trim, make_buckets (num_repeats per image,
each bucket cut into ceil(n / B) chunks, last one partial; chunk order shuffled per epoch),
process_caption (caption_dropout, keep_tokens, shuffle_caption, caption_tag_dropout), flip_aug.

Data: `prepare.py`: COCO val2017 (4,752 images with LVIS labels) indexed in place, a tag caption
per image ("zoo_style, " + its LVIS categories), subsets focus (num_repeats 3) / base (1).

forebay: integer `weights` (repeats), `Plan(batching=forebay.Buckets(sizes=kohya's resolutions, of=kohya's assignment))`, `forebay.Image()`,
`forebay.Text("caption", CaptionDropout(0.05), TagShuffle(keep=1), TagDropout(0.1, keep=1))`,
`.transform(forebay.Resize(None, fit=forebay.Fit.COVER), forebay.HFlip())`.

Check (`python zoo/sd_kohya/check.py DATA`):
| | kohya | forebay |
|---|---|---|
| bucket assignment | | 99.2% native (log aspect), 100% with `Buckets(of=)` |
| batches single-bucket | yes | yes |
| uses per epoch | num_repeats | num_repeats; each bucket's last uses mod B (46) wait for the next epoch |
| batches / epoch | 988 (11 partial) | 977 (all full) |
| batches per bucket (TV) | | 0.007 |
| pixels, shrinking (cv2 area) | | 0.59 mean abs levels (worst 1.6) |
| pixels, enlarging (Lanczos) | | 1.98 (worst 5.3; forebay bilinear) |
| caption dropout | 0.049 | 0.050 |
| tags kept per caption | 6.30 | 6.30 |
| which tag leads after shuffle (TV) | | 0.006 |

Gaps found:
- FIXED: no cover crop. `forebay.Resize(None, fit=forebay.Fit.COVER)`: per bucket, resized on kohya's whole-pixel grid
  (int(x + 0.5) sizes, (resized - out) // 2 trim), flip with `flip`. A continuous centring was
  half a pixel off on odd trims (4.4 levels mean; now 0.59).
- OPEN (gap A): kohya emits each bucket's last partial batch; forebay keeps batches full and
  carries the leftovers into the next epoch.
- OPEN (small): forebay's native bucket choice uses log aspect distance (kohya linear): pass
  `Buckets(of=)` for exact. Enlarging uses bilinear (kohya Lanczos). No random trim (random_crop).
