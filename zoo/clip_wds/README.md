# CLIP on webdataset shards (OpenCLIP)

Canonical: OpenCLIP `get_wds_dataset` (open_clip_train/data.py): tar shards -> decode -> rename
(image = jpg, text = txt) -> tokenize (open_clip tokenizer) -> `open_clip.image_transform`
(train: RandomResizedCrop(224, scale (0.9, 1), bicubic, antialias) + Normalize(CLIP); eval: Resize
224 bicubic + CenterCrop) -> batched. reference.py uses open_clip's own transforms and tokenizer
over `webdataset`.

Data: `python zoo/clip_wds/prepare.py COCO_VAL2017 captions_val2017.json OUT`: 10 shards of COCO
val2017 (key.jpg, key.txt = first caption, key.captions = all), indexed zero-copy by
`forebay.index.shards`.
forebay: `forebay.Pipeline(plan, forebay.Image(), forebay.Text("txt", tokenizer=open_clip.get_tokenizer(...)))`
`.transform(forebay.RandomResizedCrop(224, scale=(0.9, 1.0)), forebay.Normalize(...))` (eval:
`forebay.Resize(224)`, `forebay.CenterCrop(224)`); several captions: `forebay.Text("captions", forebay.text.Choice("\n"))`.

Check (`python zoo/clip_wds/check.py OUT`):
| | result |
|---|---|
| every key once per epoch | 5,000 / 5,000 |
| caption tokens for the same key | identical, 5,000 / 5,000 |
| eval images vs OpenCLIP | PSNR median 35.8 dB, p5 25.8 (bicubic + antialias; DCT-scaled decode) |
| Choice over 5 captions | uniform (0.199-0.203 over 50k draws in the unit test), deterministic |

Gaps found:
- FIXED (new feature): text. forebay delivered no strings at all: `forebay.Text(column, *ops,
  tokenizer=)` with deterministic per-use ops (forebay.text: Choice, TagShuffle, TagDropout,
  CaptionDropout, kohya semantics) and a batch tokenizer.
- FIXED: bicubic + antialias resize (`forebay.Resize(interpolation=forebay.Interpolation.BICUBIC)`: PIL / torchvision's filter on
  the GPU and CPU resize paths; median PSNR 34.5 -> 35.8 dB). The rest is DCT-scaled decoding.

## Text in a column instead of tar members
- Files + a table (csv / parquet / jsonl of path, caption): `forebay.index.table(manifest_dir,
  rows_path="meta.parquet", file_columns={"image": forebay.index.File()})`, then `forebay.Text("caption")`.
- Lance with an image blob column and a caption column: `forebay.Text("caption")` reads the column from
  the Lance table.
- Parquet with embedded image bytes (Hugging Face datasets, LAION / DataComp-style tables): not
  readable as byte ranges, so ingest once: `python -m forebay.tools.ingest_parquet DATASET_DIR
  'train-*.parquet' --blob image` (bytes verbatim into a blob column, other columns kept;
  test: tests/test_ingest_parquet.py). All three checked on COCO captions: captions match per row.
