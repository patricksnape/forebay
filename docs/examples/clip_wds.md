# CLIP image-text training on webdataset shards (OpenCLIP)

## What the canonical loader does
OpenCLIP `get_wds_dataset` (`open_clip_train/data.py`): tar shards, decode, rename (`image` = jpg, `text` = txt), tokenize with the open_clip tokenizer, then `open_clip.image_transform` (train: `RandomResizedCrop(224, scale=(0.9, 1), bicubic, antialias)` + CLIP `Normalize`; eval: `Resize(224)` bicubic + `CenterCrop`), then batching. `reference.py` uses open_clip's own transforms and tokenizer over `webdataset`.

## The forebay pipeline
Data: `python zoo/clip_wds/prepare.py COCO_VAL2017 captions_val2017.json OUT` makes 10 shards of COCO val2017 (`key.jpg`, `key.txt` = first caption, `key.captions` = all). The tars are indexed zero-copy by `forebay.index.shards`.

```python
--8<-- "zoo/clip_wds/forebay_loader.py"
```

- [`Pipeline.image`][forebay.Pipeline.image]: train is `size=224, scale=(0.9, 1.0)`; eval is `crop=forebay.Crop.CENTER`. `interpolation=forebay.Interpolation.BICUBIC` selects PIL's / torchvision's antialiased bicubic filter on the GPU and CPU resize paths.
- [`forebay.Normalize`][forebay.Normalize] applies the CLIP mean and std.
- [`Pipeline.text`][forebay.Pipeline.text] tokenizes a column. Any callable tokenizer works (open_clip's, run in worker processes here); [`forebay.Tokenizer`][forebay.Tokenizer] is forebay's own Rust tokenizer (`forebay.Tokenizer.clip()`, same tokens as the check shows). For several captions per sample use `.text("captions", forebay.Choice("\n"))` ([`Choice`][forebay.Choice]: deterministic per use).

Text can also live outside the tars: files plus a csv / parquet / jsonl table (`index_table(root, "meta.parquet", files={"image": File()})` then `.text("caption")`), or a Lance table with an image blob column and a caption column. Parquet with embedded image bytes (Hugging Face, LAION / DataComp style) is not readable as byte ranges: ingest once with `python -m forebay.tools.ingest_parquet OUT 'train-*.parquet' --blob image`. See [`forebay.index.table`][forebay.index.table].

## Checked against the canonical loader
`python zoo/clip_wds/check.py OUT`.

| | result |
|---|---|
| every key once per epoch | 5,000 / 5,000 |
| caption tokens for the same key | identical, 5,000 / 5,000 |
| eval images vs OpenCLIP | PSNR median 35.8 dB, p5 25.8 (bicubic + antialias; DCT-scaled decode) |
| `Choice` over 5 captions | uniform (0.199-0.203 over 50k draws), deterministic |

## Throughput
COCO webdataset, batch 256. Measured on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads), data in the page cache, samples/s in steady state (median of alternating runs). "As-is" is forebay on the data as it is (indexed in place, default settings); "baked + tuned" is forebay on data prepared with [`bake_for`][forebay.bake_for] and settings from [`tune`][forebay.tune]. Method: [Performance](../performance/index.md).

| canonical (open_clip wds, 8 workers) | as-is | baked + tuned |
|---|---|---|
| 889/s | 3,315/s (x3.7; CPU JPEG decode bound) | 11,392/s (x12.8; antialiased bicubic as open_clip, `forebay.Tokenizer`) |

## Caveats
- Output pixels differ from OpenCLIP's by the DCT-scaled decode (median PSNR 35.8 dB), not by the crop distribution.
- The baked path uses forebay's tokenizer, not open_clip's (same tokens on COCO captions); open_clip's tokenizer in worker processes caps the loader near 9k/s.
