# Load image–text pairs from WebDataset { #clip-image-text-training-on-webdataset-shards-openclip }

To train a CLIP model you need images and tokenized captions that stay in pairs. Large
collections often come as WebDataset shards, tar files that hold an image and its caption
next to each other. This example reads such shards in place and matches OpenCLIP's
training input.

## What the original loader does { #what-the-canonical-loader-does }

The original loader is `get_wds_dataset` in OpenCLIP's `open_clip_train/data.py`. It reads
the tar shards, decodes the images, and renames the fields so that `image` is the `jpg`
file and `text` the `txt` file. It tokenizes the text with open_clip's tokenizer and
applies `open_clip.image_transform`.

| | Transform |
|---|---|
| Training | `RandomResizedCrop(224, scale=(0.9, 1), bicubic, antialias)`, then CLIP's `Normalize` |
| Evaluation | bicubic `Resize(224)` and `CenterCrop`, then CLIP's `Normalize` |

`reference.py` runs open_clip's own transforms and tokenizer over `webdataset`.

## The Forebay pipeline

First make 10 shards from the COCO val2017 images.

```sh
python zoo/clip_wds/prepare.py COCO_VAL2017 captions_val2017.json OUT
```

Each sample has three files in a shard. `key.jpg` is the image, `key.txt` its first
caption, and `key.captions` all of its captions. `forebay.index.shards` records where each
file sits in the tars. It does not copy them.

```python
--8<-- "zoo/clip_wds/forebay_loader.py"
```

[`forebay.Image`][forebay.Image] reads the image. For training, `RandomResizedCrop` takes
a crop of between 90% and 100% of its area. `Interpolation.BICUBIC` selects the
antialiased bicubic filter that PIL and torchvision use, whether the resize runs on the
GPU or the CPU. [`forebay.Normalize`][forebay.Normalize] applies CLIP's mean and standard
deviation.

### Tokenize the captions

[`forebay.Text`][forebay.Text] reads the captions and tokenizes them. You can pass any
callable as the tokenizer. The loader above can run open_clip's in worker processes.
Forebay also has a tokenizer of its own, written in Rust.
[`forebay.text.Tokenizer.clip()`][forebay.text.Tokenizer] gives the same tokens as
open_clip's, as the check below shows.

If each image has several captions, let [`Choice`][forebay.text.Choice] pick one at random
each time the image is used. The choice depends only on the plan's seed and the sample, so
you can reproduce it.

```python
forebay.Text("captions", forebay.text.Choice("\n"))
```

### Captions outside the tars

Your captions may live somewhere other than next to the images.

| Where the captions are | What to do |
|---|---|
| A CSV, Parquet or JSONL table that names the image files | `forebay.index.table(manifest_dir, rows_path="meta.parquet", file_columns={"image": forebay.index.File()})`, then `forebay.Text("caption")` |
| A Lance table with an image blob column and a caption column | Index it with `forebay.index.lance`, then read both columns. |
| Parquet files that also hold the image bytes, as Hugging Face, LAION and DataComp publish them | Copy them once with `forebay.ingest.parquet(dataset_dir, "train-*.parquet", ["image"])`. Images inside Parquet cannot be read as byte ranges. |

See [`forebay.index.table`][forebay.index.table] for the details.

## Checked against the original loader { #checked-against-the-canonical-loader }

`python zoo/clip_wds/check.py OUT` compares the two loaders key by key.

| | result |
|---|---|
| every key once per epoch | 5,000 / 5,000 |
| caption tokens for the same key | identical, 5,000 / 5,000 |
| eval images vs OpenCLIP | PSNR median 35.8 dB, p5 25.8 (bicubic + antialias; DCT-scaled decode) |
| `Choice` over 5 captions | uniform (0.199-0.203 over 50k draws), deterministic |

PSNR measures how close two images are, in decibels. Higher is closer. The evaluation
images are not identical because Forebay decodes each JPEG at a reduced size before it
resizes it.

## Throughput

The workload is the COCO shards in batches of 256.
See [Performance](../performance/index.md#method) for the timing and memory measurements.

<!-- zoo:rates -->

=== "A100"

    A100 40 GB with 16 CPU cores. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (28 workers) | 1,981/s | 0.46× | 26.01 GiB | 0.30 GiB | 5.81 s |
    | Optimised PyTorch (16 workers) | 4,300/s | 1.00× | 6.99 GiB | 0.33 GiB | 1.81 s |
    | Forebay default | 7,439/s | 1.73× | 1.19 GiB | 0.75 GiB | 0.19 s |
    | Forebay primed | 18,226/s | 4.24× | 0.95 GiB | 0.69 GiB | 0.21 s |

=== "Local Ryzen"

    Ryzen 5 3600 with an RTX 2060 SUPER. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (12 workers) | 1,206/s | 0.52× | 7.39 GiB | 0.15 GiB | 4.82 s |
    | Optimised PyTorch (12 workers) | 2,338/s | 1.00× | 3.64 GiB | 0.33 GiB | 2.54 s |
    | Forebay default | 4,650/s | 1.99× | 1.20 GiB | 0.91 GiB | 0.48 s |
    | Forebay primed | 11,499/s | 4.92× | 1.32 GiB | 0.72 GiB | 0.39 s |

<!-- /zoo:rates -->

The first batch includes starting the workers and opening the shards.

## Caveats

- The pixels differ from OpenCLIP's (median PSNR 35.8 dB) because Forebay decodes at a
  reduced DCT scale. The crops follow the same distribution.
- The primed rows use Forebay's tokenizer instead of open_clip's. The two give the same
  tokens on the COCO captions. With open_clip's tokenizer in worker processes, the loader
  cannot go much above 9,000 samples/s.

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
