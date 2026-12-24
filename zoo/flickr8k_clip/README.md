# CLIP training input: Flickr8k from its Lance release (lance-deeplearning-recipes)

## Original loader

The [lance-deeplearning-recipes CLIP example](https://github.com/lancedb/lance-deeplearning-recipes/tree/27ddd608177205cc6f6fc9302f38b2d9df6dd56c/examples/clip-training)
(`reference.py`, its loading functions, transforms and `CLIPLanceDataset` as written). Each item is two Lance
`take`s: the image, decoded with OpenCV, then ToTensor, Resize to 128 x 128 and Normalize to [-1, 1]; and the
longest of the image's five captions, tokenised with bert-base-cased to 18 tokens. A torch DataLoader batches
32, unshuffled.

## Forebay pipeline

The same Lance dataset, indexed in place (its images are a plain binary column in Lance's legacy file
format). The image engine decodes each JPEG at full size and resizes on its CPU threads, whose filter is
torchvision's antialiased bilinear; `.transform` normalises on the GPU. `forebay.Text` takes the longest caption
(`forebay.text.Longest`, over the list-of-strings column) and tokenises it with `forebay.text.Tokenizer` built from the
same bert-base-cased tokenizer; a map stage adds BERT's attention mask and token types.

## Data

The [Flickr8k Lance dataset on Kaggle](https://www.kaggle.com/datasets/heyytanay/flickr-8k-lance) (CC0),
8,091 images in 1.1 GB.

## Check

`python zoo/flickr8k_clip/check.py flickr8k.lance`, 30 batches of 32:

| | recipe | Forebay |
|---|---|---|
| rows | in order | the same order |
| token ids | longest caption, bert-base-cased, 18 tokens | equal for all 960 rows |
| attention masks | | equal for all 960 rows |
| pixels | OpenCV + torchvision | within 0.97 of a level (mean 0.26) |

## Throughput

`python zoo/flickr8k_clip/bench.py flickr8k.lance BAKE_DIR`, batches of 32. As-is, decoding the full-size JPEGs on the
CPU sets the pace. Primed, the images are stored at 128 x 128 and the tokenizer on the training thread is the largest
cost. [Performance](../../docs/performance/index.md) has the results.

## Differences

- Forebay's bilinear resize on the GPU averages over each output pixel's footprint and differs from torchvision's by 1.4
  levels on average, so this loader resizes on the CPU to match the recipe.
- The recipe's loader needs `pylance`; Forebay reads the dataset with its own Lance support.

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
