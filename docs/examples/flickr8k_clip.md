# Read Flickr8k images and captions { #flickr8k-clip-training-from-its-lance-release }

Flickr8k has five captions for each image. This example trains a CLIP-style model on the
longest one. It reads the dataset's Lance release in place, and matches the pixels and
tokens of the recipe it comes with.

## What the original loader does { #what-the-canonical-loader-does }

The original loader is the CLIP training example of
[lance-deeplearning-recipes](https://github.com/lancedb/lance-deeplearning-recipes/tree/27ddd608177205cc6f6fc9302f38b2d9df6dd56c/examples/clip-training).
Each item takes two Lance `take` calls.

- **The image** is decoded with OpenCV, converted to a tensor, resized to 128 x 128 and
  normalised to [-1, 1].
- **The caption** is the longest of the five, tokenized with bert-base-cased to 18 tokens.

A torch `DataLoader` makes batches of 32 without shuffling.

## The Forebay pipeline

```python
--8<-- "zoo/flickr8k_clip/forebay_loader.py"
```

The images are a plain binary column in Lance's legacy file format, so the
[manifest](../concepts/manifest.md) can record each JPEG as a byte range and nothing is
copied. [Lance datasets written elsewhere](../guides/ingest.md#lance-datasets) describes
which layouts work.

**To match the pixels**, [`forebay.Image`][forebay.Image] uses two options.
`dct_scaling=False` decodes each image at full size. `resize_on=forebay.On.CPU`
resizes it on the CPU threads. The filter is torchvision's antialiased bilinear, there and on the GPU.

**To match the tokens**, [`forebay.Text`][forebay.Text] reads the list of captions and
[`forebay.text.Longest`][forebay.text.Longest] keeps the longest.
[`forebay.text.Tokenizer`][forebay.text.Tokenizer] tokenizes it in Rust with the
bert-base-cased vocabulary. A map stage, `BertInputs`, adds the attention mask and token
types that BERT expects.

## Checked against the original loader { #checked-against-the-canonical-loader }

`python zoo/flickr8k_clip/check.py flickr8k.lance` reads the rows in order with both
loaders. The recipe's own dataset class provides the tokens and pixels to compare with.

| | recipe | Forebay |
|---|---|---|
| rows | in order | the same order |
| token ids | longest caption, bert-base-cased, 18 tokens | equal for all 960 rows |
| attention masks | | equal for all 960 rows |
| pixels | OpenCV and torchvision | within 0.97 of a level (mean 0.26) |

A level is a difference of one in an 8-bit pixel value.

## Throughput

The workload is the 8,091 images of the Lance release in the recipe's batches of 32.
See [Performance](../performance/index.md#method) for the timing and memory measurements.

<!-- zoo:rates -->

=== "A100"

    A100 40 GB with 16 CPU cores. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (28 workers) | 870/s | 0.15× | 2.95 GiB | 0.02 GiB | 1.87 s |
    | Optimised PyTorch (16 workers) | 5,656/s | 1.00× | 9.67 GiB | 0.02 GiB | 102.98 s |
    | Forebay default | 8,157/s | 1.44× | 0.08 GiB | 0.00 GiB | 0.06 s |
    | Forebay primed | 24,256/s | 4.29× | 0.04 GiB | 0.00 GiB | 0.04 s |

=== "Local Ryzen"

    Ryzen 5 3600 with an RTX 2060 SUPER. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (12 workers) | 1,132/s | 0.28× | 0.51 GiB | 0.02 GiB | 0.67 s |
    | Optimised PyTorch (12 workers) | 4,086/s | 1.00× | 6.38 GiB | 0.02 GiB | 39.83 s |
    | Forebay default | 5,203/s | 1.27× | 0.07 GiB | 0.00 GiB | 0.04 s |
    | Forebay primed | 47,103/s | 11.53× | 0.04 GiB | 0.00 GiB | 0.02 s |

<!-- /zoo:rates -->

## Caveats

- The recipe's loader needs `pylance`. Forebay reads this dataset with its own Lance
  support.

## Upstream
[lancedb/lance-deeplearning-recipes](https://github.com/lancedb/lance-deeplearning-recipes/tree/27ddd608177205cc6f6fc9302f38b2d9df6dd56c) at commit `27ddd608177205cc6f6fc9302f38b2d9df6dd56c` (commit of 2025-06-09, the current head; no releases).

- The "upstream default" row runs the notebook's functions and dataset class, copied.
- Upstream's own machine settings: no workers, batches of 32, not shuffled. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| image and caption reads | [`examples/clip-training/clip-training.ipynb`, line 138](https://github.com/lancedb/lance-deeplearning-recipes/blob/27ddd608177205cc6f6fc9302f38b2d9df6dd56c/examples/clip-training/clip-training.ipynb?plain=1#L138-L149) |
| dataset, `__getitem__` | [`examples/clip-training/clip-training.ipynb`, line 188](https://github.com/lancedb/lance-deeplearning-recipes/blob/27ddd608177205cc6f6fc9302f38b2d9df6dd56c/examples/clip-training/clip-training.ipynb?plain=1#L188-L220) |
| transforms | [`examples/clip-training/clip-training.ipynb`, line 160](https://github.com/lancedb/lance-deeplearning-recipes/blob/27ddd608177205cc6f6fc9302f38b2d9df6dd56c/examples/clip-training/clip-training.ipynb?plain=1#L160-L164) |
| `DataLoader` | [`examples/clip-training/clip-training.ipynb`, line 393](https://github.com/lancedb/lance-deeplearning-recipes/blob/27ddd608177205cc6f6fc9302f38b2d9df6dd56c/examples/clip-training/clip-training.ipynb?plain=1#L393-L398) |

Where our loader differs from upstream's:

- `pin_memory=True`, and persistent workers where the sweep picks any
