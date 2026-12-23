# Flickr8k CLIP training from its Lance release

## What the canonical loader does

The canonical loader is the CLIP training example of
[lance-deeplearning-recipes](https://github.com/lancedb/lance-deeplearning-recipes/tree/27ddd608177205cc6f6fc9302f38b2d9df6dd56c/examples/clip-training),
which reads Flickr8k from a Lance dataset. Each item is two Lance `take`s. The image is decoded with OpenCV,
converted to a tensor, resized to 128 x 128 and normalised to [-1, 1]. The caption is the longest of the
image's five, tokenised with bert-base-cased to 18 tokens. A torch DataLoader batches 32 items without
shuffling.

## The Forebay pipeline

```python
--8<-- "zoo/flickr8k_clip/forebay_loader.py"
```

- Forebay reads the same Lance dataset in place: its images are a plain binary column in Lance's legacy file
  format, so the [manifest](../concepts/manifest.md) records each JPEG as a byte range
  ([Lance datasets written elsewhere](../guides/ingest.md#lance-datasets)).
- [`forebay.Image`][forebay.Image] decodes each image at full size and resizes it on its CPU
  threads, whose filter is torchvision's antialiased bilinear, so the pixels match the recipe's.
- [`forebay.Text`][forebay.Text] reads the list of captions, [`forebay.text.Longest`][forebay.text.Longest]
  takes the longest, and [`forebay.text.Tokenizer`][forebay.text.Tokenizer] tokenises it in Rust with the same
  bert-base-cased vocabulary. A map stage adds the attention mask and token types that BERT takes.

## Checked against the canonical loader

`python zoo/flickr8k_clip/check.py flickr8k.lance` runs the check. Both loaders read the rows in order, and
for every row the recipe's own dataset class provides the expected tokens and pixels.

| | recipe | Forebay |
|---|---|---|
| rows | in order | the same order |
| token ids | longest caption, bert-base-cased, 18 tokens | equal for all 960 rows |
| attention masks | | equal for all 960 rows |
| pixels | OpenCV and torchvision | within 0.97 of a level (mean 0.26) |

## Throughput

The workload is the 8,091 images of the Lance release at the recipe's batch of 32. Figures are samples/s in
steady state, the median of alternating runs, on an A100-SXM4-80GB with 16 CPU cores and 64 GiB of RAM (Modal) and the data in the page cache. Other work was running on the machine at the time, at a load average
of about 5. "As-is" is Forebay on the Lance dataset indexed in place with default settings. "Primed + tuned" is
Forebay on data prepared with [`prime_for`][forebay.priming.prime_for], with settings from [`tune`][forebay.tune].
[Performance](../performance/index.md) describes the method.

| loader | rate | vs canonical | RAM added | VRAM added | first batch |
|---|---|---|---|---|---|
| recipe (Lance take + OpenCV, workers 12) | 1,216/s |  | 1.2 GB | 0.0 GB | 0.93 s |
| Forebay as-is (Lance, in place) | 8,972/s | x7.4 | 0.1 GB | 0.1 GB | 0.06 s |
| Forebay primed + tuned | 10,402/s | x8.6 | 0.0 GB | 0.0 GB | 0.03 s |

As-is, Forebay is bound by decoding the full-size JPEGs on the CPU (all 16 cores). The primed dataset stores the
images at 128 x 128; then 3 cores and a 7% busy GPU deliver 10.7k samples/s, and the text stage on the training
thread is the largest cost.

## Caveats

- Forebay's GPU resize uses its own footprint-averaged bilinear filter, which is on average 1.4 levels from
  torchvision's. The loader resizes on the CPU to match the recipe; a pipeline that does not need
  torchvision's exact pixels can resize on the GPU instead.
- The recipe's loader needs `pylance`; Forebay reads the dataset with its own built-in Lance support.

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
