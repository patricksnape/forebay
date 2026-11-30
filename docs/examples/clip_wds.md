# CLIP image-text training on webdataset shards (OpenCLIP)

## What the canonical loader does
The canonical loader is OpenCLIP's `get_wds_dataset` in `open_clip_train/data.py`. It reads tar shards, decodes them, renames the fields (`image` = jpg, `text` = txt) and tokenizes the text with the open_clip tokenizer. It then applies `open_clip.image_transform` and batches the result. For training the transform is `RandomResizedCrop(224, scale=(0.9, 1), bicubic, antialias)` followed by CLIP's `Normalize`; for evaluation it is a bicubic `Resize(224)` followed by `CenterCrop`. `reference.py` uses open_clip's own transforms and tokenizer over `webdataset`.

## The forebay pipeline
`python zoo/clip_wds/prepare.py COCO_VAL2017 captions_val2017.json OUT` makes 10 shards of COCO val2017. Each sample has `key.jpg`, `key.txt` (the first caption) and `key.captions` (all captions). `forebay.index.shards` indexes the tars without copying them.

```python
--8<-- "zoo/clip_wds/forebay_loader.py"
```

- [`Pipeline.image`][forebay.Pipeline.image] does the training crop at 224 with a scale range of (0.9, 1.0), and a centre crop for evaluation. Bicubic interpolation selects the antialiased bicubic filter of PIL and torchvision on both the GPU and the CPU resize paths.
- [`forebay.Normalize`][forebay.Normalize] applies the CLIP mean and std.
- [`Pipeline.text`][forebay.Pipeline.text] tokenizes a column. Any callable tokenizer works; here open_clip's runs in worker processes. [`forebay.Tokenizer`][forebay.Tokenizer] is forebay's own Rust tokenizer, and `forebay.Tokenizer.clip()` gives the same tokens as open_clip's, as the check shows. For several captions per sample, write `.text("captions", forebay.Choice("\n"))`. [`Choice`][forebay.Choice] picks one caption per use, deterministically.

Text can also live outside the tars. One option is files plus a csv, parquet or jsonl table: index them with `index_table(root, "meta.parquet", files={"image": File()})`, then read the caption with `.text("caption")`. Another is a Lance table with an image blob column and a caption column. Parquet with embedded image bytes, in the Hugging Face, LAION and DataComp style, cannot be read as byte ranges. Ingest it once with `python -m forebay.tools.ingest_parquet OUT 'train-*.parquet' --blob image`. [`forebay.index.table`][forebay.index.table] has the details.

## Checked against the canonical loader
`python zoo/clip_wds/check.py OUT` runs the check.

| | result |
|---|---|
| every key once per epoch | 5,000 / 5,000 |
| caption tokens for the same key | identical, 5,000 / 5,000 |
| eval images vs OpenCLIP | PSNR median 35.8 dB, p5 25.8 (bicubic + antialias; DCT-scaled decode) |
| `Choice` over 5 captions | uniform (0.199-0.203 over 50k draws), deterministic |

## Throughput
The workload is the COCO webdataset at batch 256. Figures are samples/s in steady state, the median of alternating runs, on an RTX 2060 SUPER (8 GB) with a Ryzen 5 3600 (6 cores, 12 threads) and the data in the page cache. "As-is" is forebay on the data as it is, indexed in place with default settings. "Primed + tuned" is forebay on data prepared with [`prime_for`][forebay.prime_for], with settings from [`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

| canonical (open_clip wds, 8 workers) | as-is | primed + tuned |
|---|---|---|
| 889/s | 3,315/s (x3.7; CPU JPEG decode bound) | 11,392/s (x12.8; antialiased bicubic as open_clip, `forebay.Tokenizer`) |

## Caveats
- Output pixels differ from OpenCLIP's because forebay decodes at a reduced DCT scale (median PSNR 35.8 dB). The crop distribution is the same.
- The primed path uses forebay's tokenizer rather than open_clip's; the two give the same tokens on COCO captions. With open_clip's tokenizer in worker processes, the loader is capped near 9k/s.
