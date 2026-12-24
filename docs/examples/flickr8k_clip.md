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
`dct_scaling=False` decodes each image at full size. `resize_on=forebay.ResizeOn.CPU`
resizes it on the CPU threads, whose filter is torchvision's antialiased bilinear.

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

The workload is the 8,091 images of the Lance release in the recipe's batches of 32. Rates
are samples per second in steady state, each the median of alternating runs. The machine
had an A100-SXM4-80GB, 16 CPU cores and 64 GiB of RAM (Modal), and the data was in the
page cache. "As-is" reads the source files in place with the default settings. "Primed"
reads a copy of the data prepared with [`prime_for`][forebay.priming.prime_for]. "Tuned"
uses the settings that [`tune`][forebay.tune] measured on this machine.
[Performance](../performance/index.md) describes the method. Other work was running on the
machine at the time, at a load average of about 5.

| loader | rate | vs original | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| recipe (Lance take + OpenCV, workers 12) | 1,216/s |  | 1.2 GB | 0.0 GB | 0.93 s |
| Forebay as-is (Lance, in place) | 8,972/s | x7.4 | 0.1 GB | 0.1 GB | 0.06 s |
| Forebay primed + tuned | 10,402/s | x8.6 | 0.0 GB | 0.0 GB | 0.03 s |

As-is, decoding the full-size JPEGs keeps all 16 cores busy. The primed copy stores the
images at 128 x 128. In a profiled run, 3 cores and a GPU that was 7% busy then delivered
10,700 samples/s. The largest remaining cost is the text stage on the training thread.

## Caveats

- **GPU resizing gives different pixels.** Forebay's bilinear filter on the GPU averages
  over each output pixel's footprint. It differs from torchvision's by 1.4 levels on
  average. This loader resizes on the CPU to match the recipe. If you do not need
  torchvision's exact pixels, you can resize on the GPU.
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
