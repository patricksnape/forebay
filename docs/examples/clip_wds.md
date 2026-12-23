# CLIP image-text training on webdataset shards (OpenCLIP)

## What the canonical loader does
The canonical loader is OpenCLIP's `get_wds_dataset` in `open_clip_train/data.py`. It reads tar shards, decodes them, renames the fields (`image` = jpg, `text` = txt) and tokenizes the text with the open_clip tokenizer. It then applies `open_clip.image_transform` and batches the result. For training the transform is `RandomResizedCrop(224, scale=(0.9, 1), bicubic, antialias)` followed by CLIP's `Normalize`; for evaluation it is a bicubic `Resize(224)` followed by `CenterCrop`. `reference.py` uses open_clip's own transforms and tokenizer over `webdataset`.

## The forebay pipeline
`python zoo/clip_wds/prepare.py COCO_VAL2017 captions_val2017.json OUT` makes 10 shards of COCO val2017. Each sample has `key.jpg`, `key.txt` (the first caption) and `key.captions` (all captions). `forebay.index.shards` indexes the tars without copying them.

```python
--8<-- "zoo/clip_wds/forebay_loader.py"
```

- [`forebay.Image`][forebay.Image] with a `RandomResizedCrop` does the training crop at 224 with a scale range of (0.9, 1.0), and a centre crop for evaluation. Bicubic interpolation selects the antialiased bicubic filter of PIL and torchvision on both the GPU and the CPU resize paths.
- [`forebay.Normalize`][forebay.Normalize] applies the CLIP mean and std.
- [`forebay.Text`][forebay.Text] reads a column of captions and tokenizes it. Any callable tokenizer works; here open_clip's runs in worker processes. [`forebay.text.Tokenizer`][forebay.text.Tokenizer] is forebay's own Rust tokenizer, and `forebay.text.Tokenizer.clip()` gives the same tokens as open_clip's, as the check shows. For several captions per sample, write `forebay.Text("captions", forebay.text.Choice("\n"))`. [`Choice`][forebay.text.Choice] picks one caption per use, deterministically.

Text can also live outside the tars. One option is files plus a csv, parquet or jsonl table: index them with `forebay.index.table(manifest_dir, rows_path="meta.parquet", file_columns={"image": forebay.index.File()})`, then read the caption with `forebay.Text("caption")`. Another is a Lance table with an image blob column and a caption column. Parquet with embedded image bytes, in the Hugging Face, LAION and DataComp style, cannot be read as byte ranges. Ingest it once with `python -m forebay.tools.ingest_parquet DATASET_DIR 'train-*.parquet' --blob image`. [`forebay.index.table`][forebay.index.table] has the details.

## Checked against the canonical loader
`python zoo/clip_wds/check.py OUT` runs the check.

| | result |
|---|---|
| every key once per epoch | 5,000 / 5,000 |
| caption tokens for the same key | identical, 5,000 / 5,000 |
| eval images vs OpenCLIP | PSNR median 35.8 dB, p5 25.8 (bicubic + antialias; DCT-scaled decode) |
| `Choice` over 5 captions | uniform (0.199-0.203 over 50k draws), deterministic |

## Throughput
The workload is the COCO webdataset at batch 256. Figures are samples/s in steady state, the median of alternating runs, on an A100-SXM4-80GB with 16 CPU cores and 64 GiB of RAM (Modal) and the data in the page cache. "As-is" is forebay on the data as it is, indexed in place with default settings. "Primed + tuned" is forebay on data prepared with [`prime_for`][forebay.priming.prime_for], with settings from [`tune`][forebay.tune]. [Performance](../performance/index.md) describes the method.

| loader | rate | vs canonical | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| open_clip wds (workers 12) | 1,578/s |  | 10.1 GB | 0.3 GB | 3.09 s |
| forebay as-is (tars) | 7,419/s | x4.7 | 3.6 GB | 0.8 GB | 23.85 s |
| forebay primed | 14,815/s | x9.4 | 0.7 GB | 1.2 GB | 0.21 s |
| forebay primed + tuned | 23,300/s | x14.8 | 1.0 GB | 1.5 GB | 1.83 s |

## Caveats
- Output pixels differ from OpenCLIP's because forebay decodes at a reduced DCT scale (median PSNR 35.8 dB). The crop distribution is the same.
- The primed path uses forebay's tokenizer rather than open_clip's; the two give the same tokens on COCO captions. With open_clip's tokenizer in worker processes, the loader is capped near 9k/s.

## Upstream
[mlfoundations/open_clip](https://github.com/mlfoundations/open_clip/tree/4cc208d3a44a2fb6d6435006a46f520d2ccc29b1) at commit `4cc208d3a44a2fb6d6435006a46f520d2ccc29b1` (v4.2.2, installed).

- The "upstream default" row runs open_clip's transform and tokenizer, imported, in a port of `get_wds_dataset`.
- Upstream's own machine settings: 4 workers, persistent. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| webdataset pipeline | [`src/open_clip_train/data.py`, line 852](https://github.com/mlfoundations/open_clip/blob/4cc208d3a44a2fb6d6435006a46f520d2ccc29b1/src/open_clip_train/data.py#L852-L1026) |
| resampled shards | [`src/open_clip_train/data.py`, line 595](https://github.com/mlfoundations/open_clip/blob/4cc208d3a44a2fb6d6435006a46f520d2ccc29b1/src/open_clip_train/data.py#L595-L660) |
| `WebLoader` | [`src/open_clip_train/data.py`, line 841](https://github.com/mlfoundations/open_clip/blob/4cc208d3a44a2fb6d6435006a46f520d2ccc29b1/src/open_clip_train/data.py#L841-L845) |
| image transform | [`src/open_clip/transform.py`, line 375](https://github.com/mlfoundations/open_clip/blob/4cc208d3a44a2fb6d6435006a46f520d2ccc29b1/src/open_clip/transform.py#L375-L500) |
| workers | [`src/open_clip_train/params.py`, line 269](https://github.com/mlfoundations/open_clip/blob/4cc208d3a44a2fb6d6435006a46f520d2ccc29b1/src/open_clip_train/params.py#L269-L270) |

Where our loader differs from upstream's:

- the shuffle buffer holds 1,000 samples, not 5,000, because the dataset has 5,000 in all
- webdataset's decode and map steps in the same order; webdataset 1.0.2, installed (its release has no tag: commit 0773837ecd298587fc89c4f944ef346ef1a6b619 sets that version)
