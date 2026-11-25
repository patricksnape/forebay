# CLIP on webdataset shards (OpenCLIP)

Canonical: OpenCLIP `get_wds_dataset` (open_clip_train/data.py): tar shards -> decode -> rename
(image = jpg, text = txt) -> tokenize (open_clip tokenizer) -> `open_clip.image_transform`
(train: RandomResizedCrop(224, scale (0.9, 1), bicubic, antialias) + Normalize(CLIP); eval: Resize
224 bicubic + CenterCrop) -> batched. reference.py uses open_clip's own transforms and tokenizer
over `webdataset`.

Data: `python zoo/clip_wds/prepare.py COCO_VAL2017 captions_val2017.json OUT`: 10 shards of COCO
val2017 (key.jpg, key.txt = first caption, key.captions = all), indexed zero-copy by
forebay.tools.index_shards.
forebay: `.image(size=224, scale=(0.9, 1))` (eval: crop="center"), `.augment(fb.Normalize(...))`,
`.text("txt", tokenizer=open_clip.get_tokenizer(...))`; several captions: `.text("captions", fb.Choice("\n"))`.

Check (`python zoo/clip_wds/check.py OUT`):
| | result |
|---|---|
| every key once per epoch | 5,000 / 5,000 |
| caption tokens for the same key | identical, 5,000 / 5,000 |
| eval images vs OpenCLIP | PSNR median 34.5 dB, p5 25.8 (bilinear vs bicubic + antialias) |
| Choice over 5 captions | uniform (0.199-0.203 over 50k draws in the unit test), deterministic |

Gaps found:
- FIXED (new feature): text. forebay delivered no strings at all: `Pipeline.text(column, *ops,
  tokenizer=)` with deterministic per-use ops (forebay.text: Choice, TagShuffle, TagDropout,
  CaptionDropout, kohya semantics) and a batch tokenizer.
- OPEN: bicubic + antialias resize (torchvision / OpenCLIP default); forebay resizes bilinear.
